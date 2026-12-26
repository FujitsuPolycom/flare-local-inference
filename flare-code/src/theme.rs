/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Built-in TUI color palettes and persistent user preferences (`~/.config/flare-code/config.toml`).

#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::{
    fs,
    io::{self, ErrorKind, Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use ratatui::style::{Color, Style};
use serde::{Deserialize, Serialize};

use crate::orchestrator::DEFAULT_COMPACTION_THRESHOLD;

const MAX_PREFERENCES_BYTES: usize = 1024 * 1024;
static CONFIG_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Complete semantic color palette for the Flare Code TUI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Palette {
    pub id: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    pub background: Color,
    pub surface: Color,
    pub surface_alt: Color,
    pub muted: Color,
    pub text: Color,
    pub cyan: Color,
    pub green: Color,
    pub purple: Color,
    pub gold: Color,
    pub red: Color,
    pub track: Color,
    pub diff_add_bg: Color,
    pub diff_del_bg: Color,
    pub approval_bg: Color,
}

impl Palette {
    /// Base style applied to both committed scrollback rows (`insert_before`) and live viewport
    /// rows so every row looks identical before and after committing.
    pub const fn transcript_style(self) -> Style {
        Style::new().bg(self.background).fg(self.text)
    }

    /// Foreground color used on filled accent badges (such as `FLARE`, `BTW`, `AUDIT`) for crisp
    /// contrast across both dark and light themes.
    pub const fn badge_fg(self) -> Color {
        match self.background {
            Color::Reset => Color::Rgb(18, 20, 24),
            bg => bg,
        }
    }
}

/// Default Flare dark navy palette aligned with `helios/src/server/dashboard.rs`.
pub const FLARE_DARK: Palette = Palette {
    id: "flare",
    name: "Flare Dark",
    description: "Default Flare dark navy with cyan and violet accents",
    background: Color::Rgb(13, 18, 28),
    surface: Color::Rgb(19, 26, 40),
    surface_alt: Color::Rgb(26, 36, 54),
    muted: Color::Rgb(126, 146, 166),
    text: Color::Rgb(221, 232, 242),
    cyan: Color::Rgb(130, 184, 204),
    green: Color::Rgb(145, 222, 139),
    purple: Color::Rgb(191, 157, 245),
    gold: Color::Rgb(244, 196, 112),
    red: Color::Rgb(240, 128, 128),
    track: Color::Rgb(50, 64, 80),
    diff_add_bg: Color::Rgb(20, 44, 30),
    diff_del_bg: Color::Rgb(52, 24, 28),
    approval_bg: Color::Rgb(34, 29, 20),
};

pub const TERMINAL_NATIVE: Palette = Palette {
    id: "terminal",
    name: "Terminal Native",
    description: "Inherits your dark terminal background with muted monochrome accents",
    background: Color::Reset,
    surface: Color::Rgb(25, 27, 32),
    surface_alt: Color::Rgb(40, 43, 50),
    muted: Color::Rgb(144, 149, 160),
    text: Color::Reset,
    cyan: Color::Rgb(154, 182, 198),
    green: Color::Rgb(132, 194, 148),
    purple: Color::Rgb(176, 166, 208),
    gold: Color::Rgb(218, 186, 126),
    red: Color::Rgb(218, 124, 128),
    track: Color::Rgb(64, 68, 78),
    diff_add_bg: Color::Rgb(22, 40, 30),
    diff_del_bg: Color::Rgb(46, 25, 29),
    approval_bg: Color::Rgb(40, 34, 24),
};

pub const TOKYO_NIGHT: Palette = Palette {
    id: "tokyo-night",
    name: "Tokyo Night",
    description: "Deep indigo night with luminous blue, green, and magenta",
    background: Color::Rgb(26, 27, 38),
    surface: Color::Rgb(31, 35, 53),
    surface_alt: Color::Rgb(41, 46, 66),
    muted: Color::Rgb(120, 130, 168),
    text: Color::Rgb(192, 202, 245),
    cyan: Color::Rgb(125, 207, 255),
    green: Color::Rgb(158, 206, 106),
    purple: Color::Rgb(187, 154, 247),
    gold: Color::Rgb(224, 175, 104),
    red: Color::Rgb(247, 118, 142),
    track: Color::Rgb(59, 66, 97),
    diff_add_bg: Color::Rgb(28, 48, 38),
    diff_del_bg: Color::Rgb(56, 28, 38),
    approval_bg: Color::Rgb(48, 40, 28),
};

pub const CATPPUCCIN_MOCHA: Palette = Palette {
    id: "catppuccin-mocha",
    name: "Catppuccin Mocha",
    description: "Soothing pastel dark palette on warm slate",
    background: Color::Rgb(30, 30, 46),
    surface: Color::Rgb(36, 39, 58),
    surface_alt: Color::Rgb(49, 50, 68),
    muted: Color::Rgb(147, 153, 178),
    text: Color::Rgb(205, 214, 244),
    cyan: Color::Rgb(137, 220, 235),
    green: Color::Rgb(166, 227, 161),
    purple: Color::Rgb(203, 166, 247),
    gold: Color::Rgb(249, 226, 175),
    red: Color::Rgb(243, 139, 168),
    track: Color::Rgb(69, 71, 90),
    diff_add_bg: Color::Rgb(30, 52, 42),
    diff_del_bg: Color::Rgb(58, 32, 44),
    approval_bg: Color::Rgb(50, 44, 34),
};

pub const CATPPUCCIN_LATTE: Palette = Palette {
    id: "catppuccin-latte",
    name: "Catppuccin Latte",
    description: "High-contrast warm light theme",
    background: Color::Rgb(239, 241, 245),
    surface: Color::Rgb(230, 233, 239),
    surface_alt: Color::Rgb(216, 220, 229),
    muted: Color::Rgb(104, 108, 130),
    text: Color::Rgb(76, 79, 105),
    cyan: Color::Rgb(16, 130, 168),
    green: Color::Rgb(48, 138, 42),
    purple: Color::Rgb(136, 57, 239),
    gold: Color::Rgb(210, 130, 22),
    red: Color::Rgb(210, 15, 57),
    track: Color::Rgb(176, 180, 194),
    diff_add_bg: Color::Rgb(218, 240, 218),
    diff_del_bg: Color::Rgb(248, 220, 226),
    approval_bg: Color::Rgb(248, 236, 208),
};

pub const GRUVBOX_DARK: Palette = Palette {
    id: "gruvbox-dark",
    name: "Gruvbox Dark",
    description: "Retro warm charcoal with earthy amber and olive tones",
    background: Color::Rgb(40, 40, 40),
    surface: Color::Rgb(50, 48, 47),
    surface_alt: Color::Rgb(68, 63, 59),
    muted: Color::Rgb(168, 153, 132),
    text: Color::Rgb(235, 219, 178),
    cyan: Color::Rgb(139, 179, 166),
    green: Color::Rgb(184, 187, 38),
    purple: Color::Rgb(211, 134, 155),
    gold: Color::Rgb(250, 189, 47),
    red: Color::Rgb(240, 102, 84),
    track: Color::Rgb(84, 77, 72),
    diff_add_bg: Color::Rgb(44, 56, 36),
    diff_del_bg: Color::Rgb(62, 34, 32),
    approval_bg: Color::Rgb(62, 52, 32),
};

pub const NORD: Palette = Palette {
    id: "nord",
    name: "Nord",
    description: "Arctic bluish-grey surfaces with frost cyan accents",
    background: Color::Rgb(46, 52, 64),
    surface: Color::Rgb(53, 60, 74),
    surface_alt: Color::Rgb(67, 76, 94),
    muted: Color::Rgb(143, 156, 178),
    text: Color::Rgb(236, 239, 244),
    cyan: Color::Rgb(136, 192, 208),
    green: Color::Rgb(163, 190, 140),
    purple: Color::Rgb(180, 142, 173),
    gold: Color::Rgb(235, 203, 139),
    red: Color::Rgb(191, 97, 106),
    track: Color::Rgb(76, 86, 106),
    diff_add_bg: Color::Rgb(46, 66, 54),
    diff_del_bg: Color::Rgb(70, 46, 52),
    approval_bg: Color::Rgb(66, 60, 46),
};

pub const DRACULA: Palette = Palette {
    id: "dracula",
    name: "Dracula",
    description: "Vibrant vampire dark with electric cyan, green, and violet",
    background: Color::Rgb(40, 42, 54),
    surface: Color::Rgb(48, 51, 66),
    surface_alt: Color::Rgb(68, 71, 90),
    muted: Color::Rgb(150, 162, 196),
    text: Color::Rgb(248, 248, 242),
    cyan: Color::Rgb(139, 233, 253),
    green: Color::Rgb(80, 250, 123),
    purple: Color::Rgb(189, 147, 249),
    gold: Color::Rgb(241, 250, 140),
    red: Color::Rgb(255, 98, 98),
    track: Color::Rgb(78, 82, 106),
    diff_add_bg: Color::Rgb(28, 52, 42),
    diff_del_bg: Color::Rgb(62, 33, 42),
    approval_bg: Color::Rgb(60, 56, 36),
};

pub const ROSE_PINE: Palette = Palette {
    id: "rose-pine",
    name: "Ros\u{e9} Pine",
    description: "Low-glare twilight plum with foam, iris, and gold",
    background: Color::Rgb(25, 23, 36),
    surface: Color::Rgb(31, 29, 46),
    surface_alt: Color::Rgb(38, 35, 58),
    muted: Color::Rgb(144, 140, 170),
    text: Color::Rgb(224, 222, 244),
    cyan: Color::Rgb(156, 207, 216),
    green: Color::Rgb(110, 186, 168),
    purple: Color::Rgb(196, 167, 231),
    gold: Color::Rgb(246, 193, 119),
    red: Color::Rgb(235, 111, 146),
    track: Color::Rgb(64, 61, 82),
    diff_add_bg: Color::Rgb(28, 48, 46),
    diff_del_bg: Color::Rgb(58, 28, 42),
    approval_bg: Color::Rgb(52, 42, 34),
};

pub const SOLARIZED_LIGHT: Palette = Palette {
    id: "solarized-light",
    name: "Solarized Light",
    description: "Classic warm cream light palette with balanced accents",
    background: Color::Rgb(253, 246, 227),
    surface: Color::Rgb(238, 232, 213),
    surface_alt: Color::Rgb(228, 221, 200),
    muted: Color::Rgb(106, 124, 128),
    text: Color::Rgb(88, 110, 117),
    cyan: Color::Rgb(24, 136, 130),
    green: Color::Rgb(106, 132, 0),
    purple: Color::Rgb(108, 113, 196),
    gold: Color::Rgb(176, 130, 0),
    red: Color::Rgb(214, 50, 47),
    track: Color::Rgb(196, 189, 168),
    diff_add_bg: Color::Rgb(233, 240, 212),
    diff_del_bg: Color::Rgb(250, 224, 218),
    approval_bg: Color::Rgb(244, 232, 198),
};

/// Ordered catalog of built-in TUI themes selectable in `/config`.
pub const BUILTIN_THEMES: &[Palette] = &[
    FLARE_DARK,
    TERMINAL_NATIVE,
    TOKYO_NIGHT,
    CATPPUCCIN_MOCHA,
    CATPPUCCIN_LATTE,
    GRUVBOX_DARK,
    NORD,
    DRACULA,
    ROSE_PINE,
    SOLARIZED_LIGHT,
];

/// Looks up a built-in theme by ID or display name (case-insensitive, `-` / `_` / space tolerant).
pub fn find_theme(query: &str) -> Option<Palette> {
    let norm = normalize_theme_key(query);
    if norm.is_empty() {
        return None;
    }
    BUILTIN_THEMES
        .iter()
        .copied()
        .find(|p| normalize_theme_key(p.id) == norm || normalize_theme_key(p.name) == norm)
}

/// Returns the index of `palette.id` inside [`BUILTIN_THEMES`] (falling back to `0`).
pub fn theme_index(id: &str) -> usize {
    let norm = normalize_theme_key(id);
    BUILTIN_THEMES
        .iter()
        .position(|p| normalize_theme_key(p.id) == norm)
        .unwrap_or(0)
}

fn normalize_theme_key(raw: &str) -> String {
    raw.trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Interactive preferences stored in `~/.config/flare-code/config.toml` when a home is available.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TuiPreferences {
    pub theme: String,
    pub auto_approve_all: bool,
    pub thinking_expanded: bool,
    pub show_telemetry: bool,
    pub worker_pane_rows: usize,
    pub compaction_threshold: f64,
    pub load_agents_md: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_server_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_server_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_server_model: Option<String>,
}

impl Default for TuiPreferences {
    fn default() -> Self {
        Self {
            theme: FLARE_DARK.id.to_owned(),
            auto_approve_all: false,
            thinking_expanded: false,
            show_telemetry: true,
            worker_pane_rows: 7,
            compaction_threshold: DEFAULT_COMPACTION_THRESHOLD,
            load_agents_md: true,
            last_server_url: None,
            last_server_name: None,
            last_server_model: None,
        }
    }
}

impl TuiPreferences {
    /// Resolves the configured [`Palette`], falling back to [`FLARE_DARK`] on unknown IDs.
    pub fn palette(&self) -> Palette {
        find_theme(&self.theme).unwrap_or(FLARE_DARK)
    }

    /// Clamps `compaction_threshold` into the safe `[0.50, 0.95]` operating range.
    pub fn clamped_compaction_threshold(&self) -> f64 {
        if self.compaction_threshold.is_finite() {
            self.compaction_threshold.clamp(0.50, 0.95)
        } else {
            DEFAULT_COMPACTION_THRESHOLD
        }
    }

    /// Clamps `worker_pane_rows` to a clean `[3, 12]` range for per-task scroll windows.
    pub fn clamped_worker_pane_rows(&self) -> usize {
        self.worker_pane_rows.clamp(3, 12)
    }

    /// Loads and normalizes preferences, using defaults for missing, unsafe, or invalid files.
    pub fn load_from(path: &Path) -> Self {
        let Ok(Some(raw)) = read_preferences_file(path) else {
            return Self::default();
        };
        let mut parsed = toml::from_str::<Self>(&raw).unwrap_or_default();
        parsed.theme = parsed.palette().id.to_owned();
        parsed.compaction_threshold = parsed.clamped_compaction_threshold();
        parsed.worker_pane_rows = parsed.clamped_worker_pane_rows();
        parsed
    }

    /// Loads preferences under `home`. Without an absolute home directory, no file can grant
    /// automatic approval.
    pub fn load_default(home: Option<&Path>) -> Self {
        let Some(path) = resolved_tui_config_path(home) else {
            return Self::default();
        };
        Self::load_from(&path)
    }

    /// Atomically saves preferences without replacing unreadable or invalid configuration.
    pub fn save_to(&self, path: &Path) -> Result<(), String> {
        let name = path
            .file_name()
            .ok_or_else(|| "preferences path has no file name".to_owned())?
            .to_string_lossy();
        let existing = read_preferences_file(path)
            .map_err(|e| format!("refusing to overwrite preferences {}: {e}", path.display()))?;
        if let Some(raw) = existing {
            toml::from_str::<Self>(&raw).map_err(|e| {
                format!(
                    "refusing to overwrite invalid preferences {}: {e}",
                    path.display()
                )
            })?;
        }
        let body = toml::to_string_pretty(self)
            .map_err(|e| format!("failed to serialize preferences: {e}"))?;
        check_preferences_size(body.len())?;

        let parent = preferences_dir(path);
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true);
        #[cfg(unix)]
        builder.mode(0o700);
        builder
            .create(parent)
            .map_err(|e| format!("failed to create config dir {}: {e}", parent.display()))?;
        #[cfg(unix)]
        if !check_preferences_parent(parent)? {
            return Err(format!("config dir {} disappeared", parent.display()));
        }

        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        options.mode(0o600);
        let pid = std::process::id();
        for _ in 0..64 {
            let seq = CONFIG_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_path = path.with_file_name(format!(".{name}.tmp.{pid}.{seq}"));
            let file = match options.open(&tmp_path) {
                Ok(file) => file,
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("failed to create {}: {e}", tmp_path.display())),
            };
            return publish_preferences(file, &tmp_path, path, body.as_bytes())
                .map_err(|e| format!("failed to persist {}: {e}", path.display()));
        }
        Err(format!(
            "failed to create a temporary file for {} after 64 attempts",
            path.display()
        ))
    }

    /// Saves preferences under `home`, returning an error without an absolute home directory.
    pub fn save_default(&self, home: Option<&Path>) -> Result<(), String> {
        let Some(path) = resolved_tui_config_path(home) else {
            return Err("cannot resolve home directory for preferences".to_owned());
        };
        self.save_to(&path)
    }
}

fn preferences_dir(path: &Path) -> &Path {
    path.parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

fn preferences_metadata(path: &Path) -> Result<Option<fs::Metadata>, String> {
    match fs::symlink_metadata(path) {
        Ok(entry) => Ok(Some(entry)),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.to_string()),
    }
}

#[cfg(unix)]
fn dir_is_world_writable_or_unreadable(dir: &Path) -> bool {
    fs::metadata(dir).map_or(true, |entry| entry.mode() & 0o002 != 0)
}

#[cfg(unix)]
fn trusted_owner(uid: u32) -> bool {
    uid == 0 || uid == unsafe { libc::geteuid() }
}

/// Rejects foreign-owned entries everywhere and symlinks in shared directories.
/// Returns whether `dir` is world-writable or unreadable, requiring `O_NOFOLLOW`.
#[cfg(unix)]
fn check_preferences_entry(dir: &Path, uid: u32, symlink: bool) -> Result<bool, String> {
    let shared = dir_is_world_writable_or_unreadable(dir);
    if !trusted_owner(uid) || (shared && symlink) {
        return Err(format!("untrusted preferences entry in {}", dir.display()));
    }
    Ok(shared)
}

#[cfg(unix)]
fn check_preferences_parent(parent: &Path) -> Result<bool, String> {
    let Some(entry) = preferences_metadata(parent)? else {
        return Ok(false);
    };
    check_preferences_entry(preferences_dir(parent), entry.uid(), entry.is_symlink())?;
    Ok(true)
}

fn check_preferences_size(len: usize) -> Result<(), String> {
    if len > MAX_PREFERENCES_BYTES {
        return Err("preferences file exceeds 1 MiB limit".to_owned());
    }
    Ok(())
}

fn read_preferences_file(path: &Path) -> Result<Option<String>, String> {
    // A shared directory can contain a pre-existing config directory even on the first save.
    #[cfg(unix)]
    if !check_preferences_parent(preferences_dir(path))? {
        return Ok(None);
    }
    let Some(entry) = preferences_metadata(path)? else {
        return Ok(None);
    };
    if !entry.is_file() && !entry.is_symlink() {
        return Err("preferences path is not a regular file".to_owned());
    }
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    let shared = check_preferences_entry(preferences_dir(path), entry.uid(), entry.is_symlink())?;
    #[cfg(unix)]
    options.custom_flags(libc::O_NONBLOCK | if shared { libc::O_NOFOLLOW } else { 0 });

    let file = options.open(path).map_err(|e| e.to_string())?;
    let metadata = file.metadata().map_err(|e| e.to_string())?;
    if !metadata.is_file() {
        return Err("preferences path is not a regular file".to_owned());
    }
    #[cfg(unix)]
    if !trusted_owner(metadata.uid()) {
        return Err("untrusted preferences file owner".to_owned());
    }
    let mut bytes = Vec::new();
    file.take((MAX_PREFERENCES_BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    check_preferences_size(bytes.len())?;
    String::from_utf8(bytes)
        .map(Some)
        .map_err(|e| e.to_string())
}

fn publish_preferences(
    mut file: fs::File,
    tmp_path: &Path,
    path: &Path,
    body: &[u8],
) -> io::Result<()> {
    let written = file.write_all(body).and_then(|()| file.sync_all());
    drop(file);
    let result = written.and_then(|()| fs::rename(tmp_path, path));
    if result.is_err() {
        let _ = fs::remove_file(tmp_path);
    }
    result
}

/// Resolves `~/.config/flare-code/config.toml` only when `home` is an absolute path.
pub(crate) fn resolved_tui_config_path(home: Option<&Path>) -> Option<PathBuf> {
    home.filter(|dir| dir.is_absolute())
        .map(|dir| default_tui_config_path(Some(dir)))
}

/// Resolves `~/.config/flare-code/config.toml` for an absolute `home`, or a fallback path under
/// `std::env::temp_dir()` scoped to the effective user ID on Unix. Default loads, default saves,
/// and interactive TUI persistence require an absolute `home` and never use the temporary path.
pub fn default_tui_config_path(home: Option<&Path>) -> PathBuf {
    if let Some(home) = home.filter(|dir| dir.is_absolute()) {
        return home.join(".config").join("flare-code").join("config.toml");
    }
    #[cfg(unix)]
    let dir = format!("flare-code-{}", unsafe { libc::geteuid() });
    #[cfg(not(unix))]
    let dir = "flare-code";
    std::env::temp_dir().join(dir).join("config.toml")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use std::os::unix::fs::{FileTypeExt, PermissionsExt, symlink};
    use tempfile::TempDir;

    // Isolate the process-wide temp directory and sequence counter from concurrent saves.
    fn with_private_temp_dir(test_name: &str, test: impl FnOnce(&Path)) {
        const CHILD_DIR: &str = "FLARE_TEST_PREFERENCES_DIR";
        if let Some(dir) = std::env::var_os(CHILD_DIR) {
            assert_eq!(std::env::temp_dir(), Path::new(&dir));
            test(Path::new(&dir));
            return;
        }
        let dir = TempDir::new().unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test_name])
            .env(CHILD_DIR, dir.path())
            .env("TMPDIR", dir.path())
            .env("TMP", dir.path())
            .env("TEMP", dir.path())
            .output()
            .unwrap();
        assert!(
            output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
            "{output:?}"
        );
    }

    #[test]
    fn missing_or_relative_home_never_reads_or_writes_preferences() {
        let test_name = concat!(
            module_path!(),
            "::missing_or_relative_home_never_reads_or_writes_preferences"
        )
        .strip_prefix(concat!(env!("CARGO_CRATE_NAME"), "::"))
        .unwrap();
        with_private_temp_dir(test_name, |dir| {
            std::env::set_current_dir(dir).unwrap();
            let path = default_tui_config_path(None);
            #[cfg(unix)]
            let name = format!("flare-code-{}", unsafe { libc::geteuid() });
            #[cfg(not(unix))]
            let name = "flare-code";
            assert_eq!(path, dir.join(name).join("config.toml"));
            let invalid_homes = [None, Some(Path::new("")), Some(Path::new("relative-home"))];
            let prefs = TuiPreferences::default();
            let error = "cannot resolve home directory for preferences";
            for home in invalid_homes {
                assert_eq!(default_tui_config_path(home), path);
                assert_eq!(resolved_tui_config_path(home), None);
                assert_eq!(prefs.save_default(home).unwrap_err(), error);
            }
            assert_eq!(
                resolved_tui_config_path(Some(dir)),
                Some(dir.join(".config").join("flare-code").join("config.toml"))
            );
            assert_eq!(fs::read_dir(dir).unwrap().count(), 0);

            let contents = "auto_approve_all = true\n";
            let planted = [
                path.clone(),
                dir.join("flare-code/config.toml"),
                dir.join(".config/flare-code/config.toml"),
                dir.join("relative-home/.config/flare-code/config.toml"),
            ];
            for file in &planted {
                fs::create_dir_all(file.parent().unwrap()).unwrap();
                fs::write(file, contents).unwrap();
            }
            assert!(TuiPreferences::load_from(&path).auto_approve_all);
            for home in invalid_homes {
                assert_eq!(TuiPreferences::load_default(home), prefs);
                assert_eq!(prefs.save_default(home).unwrap_err(), error);
            }
            for file in &planted {
                assert_eq!(fs::read_to_string(file).unwrap(), contents);
            }
        });
    }

    #[test]
    fn invalid_preferences_survive_save_attempts() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        for raw in [b"worker_pane_rows = -1".as_slice(), b"theme = [", b"#\xff"] {
            fs::write(&path, raw).unwrap();
            assert_eq!(TuiPreferences::load_from(&path), TuiPreferences::default());
            let err = TuiPreferences::default().save_to(&path).unwrap_err();
            if std::str::from_utf8(raw).is_ok() {
                assert!(err.starts_with("refusing to overwrite invalid preferences "));
            } else {
                assert!(err.starts_with("refusing to overwrite preferences "));
            }
            assert_eq!(fs::read(&path).unwrap(), raw);
            assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
        }
    }

    #[test]
    fn preferences_size_limit_preserves_the_last_readable_file() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        let mut raw = b"auto_approve_all = true\n#".to_vec();
        raw.resize(MAX_PREFERENCES_BYTES, b'x');
        fs::write(&path, &raw).unwrap();
        assert!(TuiPreferences::load_from(&path).auto_approve_all);
        let oversized = TuiPreferences {
            last_server_name: Some("x".repeat(MAX_PREFERENCES_BYTES)),
            ..Default::default()
        };
        assert!(oversized.save_to(&path).is_err());
        assert_eq!(fs::read(&path).unwrap(), raw);

        raw.push(b'x');
        fs::write(&path, &raw).unwrap();
        let prefs = TuiPreferences::default();
        assert_eq!(TuiPreferences::load_from(&path), prefs);
        let err = prefs.save_to(&path).unwrap_err();
        assert!(err.ends_with("preferences file exceeds 1 MiB limit"));
        assert_eq!(fs::read(&path).unwrap(), raw);
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn preferences_reject_directories_and_clean_up_failed_renames() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        let prefs = TuiPreferences::default();
        assert!(prefs.save_to(Path::new("")).is_err());
        fs::create_dir(&path).unwrap();
        assert_eq!(TuiPreferences::load_from(&path), prefs);
        assert!(prefs.save_to(&path).is_err());
        assert!(path.is_dir());

        let tmp = dir.path().join("pending");
        let file = fs::File::create_new(&tmp).unwrap();
        assert!(publish_preferences(file, &tmp, &path, b"theme = 'nord'").is_err());
        assert!(path.is_dir());
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn preferences_do_not_wait_for_a_fifo_writer() {
        use std::{ffi::CString, os::unix::ffi::OsStrExt, sync::mpsc, time::Duration};

        let dir = TempDir::new().unwrap();
        let fifo = dir.path().join("pipe");
        let link = dir.path().join("config.toml");
        let name = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
        symlink(&fifo, &link).unwrap();
        let (send, receive) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let prefs = TuiPreferences::default();
            for path in [&fifo, &link] {
                assert_eq!(TuiPreferences::load_from(path), prefs);
                assert!(prefs.save_to(path).is_err());
            }
            assert!(fs::metadata(fifo).unwrap().file_type().is_fifo());
            assert!(link.is_symlink());
            send.send(()).unwrap();
        });
        receive.recv_timeout(Duration::from_secs(5)).unwrap();
        worker.join().unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn preference_saves_skip_existing_temp_files_and_symlinks() {
        let test_name = concat!(
            module_path!(),
            "::preference_saves_skip_existing_temp_files_and_symlinks"
        )
        .strip_prefix(concat!(env!("CARGO_CRATE_NAME"), "::"))
        .unwrap();
        with_private_temp_dir(test_name, |dir| {
            let target = dir.join("target");
            fs::write(&target, "preserve").unwrap();
            let tmp = |seq| dir.join(format!(".config.toml.tmp.{}.{seq}", std::process::id()));
            let first = CONFIG_TMP_SEQ.load(Ordering::Relaxed);
            symlink(&target, tmp(first)).unwrap();
            fs::write(tmp(first + 1), "occupied").unwrap();
            let path = dir.join("config.toml");
            let prefs = TuiPreferences {
                theme: "nord".into(),
                ..Default::default()
            };
            prefs.save_to(&path).unwrap();
            assert_eq!(TuiPreferences::load_from(&path), prefs);
            assert_eq!(fs::metadata(&path).unwrap().mode() & 0o777, 0o600);
            assert_eq!(fs::read_to_string(&target).unwrap(), "preserve");
            assert_eq!(fs::read_link(tmp(first)).unwrap(), target);
            assert_eq!(fs::read_to_string(tmp(first + 1)).unwrap(), "occupied");
            assert_eq!(fs::read_dir(dir).unwrap().count(), 4);

            let start = CONFIG_TMP_SEQ.load(Ordering::Relaxed);
            for seq in start..start + 64 {
                fs::write(tmp(seq), "occupied").unwrap();
            }
            assert!(TuiPreferences::default().save_to(&path).is_err());
            assert_eq!(TuiPreferences::load_from(&path), prefs);
            assert_eq!(fs::read_dir(dir).unwrap().count(), 68);
        });
    }

    #[cfg(unix)]
    #[test]
    fn preference_directories_are_private_without_changing_existing_permissions() {
        let home = TempDir::new().unwrap();
        let path = default_tui_config_path(Some(home.path()));
        let parent = path.parent().unwrap();
        let prefs = TuiPreferences {
            auto_approve_all: true,
            ..Default::default()
        };
        prefs.save_default(Some(home.path())).unwrap();
        assert_eq!(TuiPreferences::load_default(Some(home.path())), prefs);
        assert_eq!(fs::metadata(parent).unwrap().mode() & 0o777, 0o700);
        fs::set_permissions(parent, fs::Permissions::from_mode(0o750)).unwrap();
        TuiPreferences::default().save_to(&path).unwrap();
        assert_eq!(fs::metadata(parent).unwrap().mode() & 0o777, 0o750);
        assert_eq!(TuiPreferences::load_from(&path), TuiPreferences::default());
    }

    #[cfg(unix)]
    #[test]
    fn shared_directories_cannot_redirect_preference_reads_or_saves() {
        let dir = TempDir::new().unwrap();
        let shared = dir.path().join("shared");
        fs::create_dir(&shared).unwrap();
        fs::set_permissions(&shared, fs::Permissions::from_mode(0o1777)).unwrap();
        let target = dir.path().join("config.toml");
        let raw = "auto_approve_all = true\n";
        fs::write(&target, raw).unwrap();
        let file_link = shared.join("config.toml");
        let dir_link = shared.join("preferences");
        symlink(&target, &file_link).unwrap();
        symlink(dir.path(), &dir_link).unwrap();
        let prefs = TuiPreferences::default();
        for path in [&file_link, &dir_link.join("config.toml")] {
            assert_eq!(TuiPreferences::load_from(path), prefs);
            assert!(prefs.save_to(path).is_err());
            assert_eq!(fs::read_to_string(&target).unwrap(), raw);
        }
        assert!(file_link.is_symlink());
        assert!(dir_link.is_symlink());
        assert!(prefs.save_to(&dir_link.join("missing.toml")).is_err());
        assert!(!dir.path().join("missing.toml").exists());
        let uid = unsafe { libc::geteuid() };
        let foreign = if uid == 1 { 2 } else { 1 };
        assert!(check_preferences_entry(&shared, foreign, false).is_err());
        assert!(check_preferences_entry(&shared, uid, true).is_err());
        assert!(check_preferences_entry(&shared, uid, false).unwrap());
        assert!(check_preferences_entry(&shared, 0, false).unwrap());
        fs::remove_file(&file_link).unwrap();
        fs::write(&file_link, raw).unwrap();
        assert!(TuiPreferences::load_from(&file_link).auto_approve_all);
        prefs.save_to(&file_link).unwrap();
        assert_eq!(TuiPreferences::load_from(&file_link), prefs);
    }

    #[cfg(unix)]
    #[test]
    fn trusted_symlinks_load_and_dangling_symlinks_fail_closed() {
        let dir = TempDir::new().unwrap();
        let uid = unsafe { libc::geteuid() };
        let foreign = if uid == 1 { 2 } else { 1 };
        assert!(check_preferences_entry(dir.path(), foreign, false).is_err());
        assert!(check_preferences_entry(dir.path(), foreign, true).is_err());
        assert!(!check_preferences_entry(dir.path(), uid, true).unwrap());
        assert!(!check_preferences_entry(dir.path(), uid, false).unwrap());
        assert!(!check_preferences_entry(dir.path(), 0, false).unwrap());

        let target = dir.path().join("real.toml");
        fs::write(&target, "auto_approve_all = true\n").unwrap();
        let valid_link = dir.path().join("valid.toml");
        symlink(&target, &valid_link).unwrap();
        assert!(TuiPreferences::load_from(&valid_link).auto_approve_all);

        let dangling = dir.path().join("dangling.toml");
        symlink(dir.path().join("missing.toml"), &dangling).unwrap();
        assert_eq!(
            TuiPreferences::load_from(&dangling),
            TuiPreferences::default()
        );
        assert!(TuiPreferences::default().save_to(&dangling).is_err());
        assert!(dangling.is_symlink());
    }

    #[cfg(unix)]
    #[test]
    fn missing_directory_requires_a_trusted_owner() {
        let dir = TempDir::new().unwrap();
        let missing = dir.path().join("missing");
        let uid = unsafe { libc::geteuid() };
        let foreign = if uid == 1 { 2 } else { 1 };
        assert!(check_preferences_entry(&missing, foreign, false).is_err());
        assert!(check_preferences_entry(&missing, uid, true).is_err());
        assert!(check_preferences_entry(&missing, uid, false).unwrap());
        assert!(check_preferences_entry(&missing, 0, false).unwrap());
    }

    #[test]
    fn builtin_themes_have_unique_ids_and_fuzzy_lookup() {
        let mut ids = std::collections::HashSet::new();
        for theme in BUILTIN_THEMES {
            assert!(ids.insert(theme.id), "duplicate theme id {}", theme.id);
            assert_eq!(find_theme(theme.id), Some(*theme));
            assert_eq!(find_theme(theme.name), Some(*theme));
        }
        assert_eq!(find_theme("Tokyo_Night"), Some(TOKYO_NIGHT));
        assert_eq!(find_theme("catppuccin latte"), Some(CATPPUCCIN_LATTE));
        assert_eq!(find_theme("nonexistent"), None);
    }

    #[test]
    fn tui_preferences_round_trip_and_clamp() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("config.toml");
        assert_eq!(TuiPreferences::load_from(&path), TuiPreferences::default());

        let prefs = TuiPreferences {
            theme: "nord".into(),
            auto_approve_all: true,
            thinking_expanded: true,
            show_telemetry: false,
            worker_pane_rows: 10,
            compaction_threshold: 0.75,
            load_agents_md: false,
            last_server_url: Some("http://192.168.1.20:8000".into()),
            last_server_name: Some("orion:8000".into()),
            last_server_model: Some("deepseek-v4".into()),
        };
        prefs.save_to(&path).unwrap();
        let loaded = TuiPreferences::load_from(&path);
        assert_eq!(loaded, prefs);
        assert_eq!(loaded.palette(), NORD);

        fs::write(
            &path,
            "theme = \"unknown\"\ncompaction_threshold = 9.0\nworker_pane_rows = 99\n",
        )
        .unwrap();
        let clamped = TuiPreferences::load_from(&path);
        assert_eq!(clamped.theme, FLARE_DARK.id);
        assert!((clamped.compaction_threshold - 0.95).abs() < 1e-9);
        assert_eq!(clamped.worker_pane_rows, 12);
    }
}
