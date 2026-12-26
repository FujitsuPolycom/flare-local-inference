/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Command-line entrypoint for interactive `flare code` TUI and headless `flare code exec`.

use std::{
    ffi::OsString,
    fs,
    io::{self, IsTerminal, Write},
    path::PathBuf,
    process::ExitCode,
    sync::{Arc, OnceLock},
};

use clap::{Args, Parser, Subcommand};
use tokio::sync::watch;

use crate::{
    AgentSession, AnswerFormat, AutoAllowApproval, AutoDenyApproval, HarnessConfig,
    client::{
        AI_GATEWAY_SERVICE_TYPE, DEFAULT_MDNS_DISCOVERY_TIMEOUT,
        StartupServerSelection, discover_servers, select_startup_server,
    },
    theme::TuiPreferences,
    tui,
};

#[derive(Debug, Parser)]
#[command(
    name = "flare code",
    version,
    about = "Native Rust coding agent for Flare ContinuationService servers"
)]
struct Cli {
    /// Explicit Flare server URL (skips mDNS discovery).
    #[arg(long, global = true)]
    url: Option<String>,

    /// Bearer API key for authenticated Flare servers.
    #[arg(long, global = true)]
    api_key: Option<String>,

    /// Allow flagged shell commands and out-of-repo file operations without prompting.
    #[arg(long, global = true)]
    allow_unsafe: bool,

    /// Skip the repository's `AGENTS.md` guidance when composing the system prompt.
    #[arg(long, global = true)]
    no_agents_md: bool,

    /// Repository root directory (defaults to the current working directory).
    #[arg(long, global = true)]
    repo: Option<PathBuf>,

    /// Reasoning effort for every turn, named from the levels the server reports; the server
    /// default applies when omitted.
    #[arg(long, global = true)]
    reasoning_effort: Option<String>,

    /// Resume a saved session ID for this repository.
    #[arg(long)]
    resume: Option<String>,

    /// Optional initial prompt submitted immediately on interactive launch.
    prompt: Option<String>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run a single non-interactive agent turn and exit.
    Exec(ExecArgs),
}

#[derive(Debug, Args)]
struct ExecArgs {
    /// Emit structured newline-delimited JSON `AgentEvent` records to stdout.
    #[arg(long)]
    json: bool,

    /// Path to a JSON Schema file constraining the final assistant answer.
    #[arg(long, conflicts_with = "output_lark")]
    output_schema: Option<PathBuf>,

    /// Path to a Lark grammar file constraining the final assistant answer.
    #[arg(long, conflicts_with = "output_schema")]
    output_lark: Option<PathBuf>,

    /// Resume a saved session ID before running this prompt.
    #[arg(long)]
    resume: Option<String>,

    /// Task prompt to execute.
    prompt: String,
}

/// Server connection and host defaults resolved once by `flare-cli` from `Configuration::load`
/// (`~/.config/flare/config.toml` or `--config`) and `flare::environment::home_directory()`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CliServerDefaults {
    pub server_url: Option<String>,
    pub api_key: Option<String>,
    pub home_dir: Option<PathBuf>,
}

fn build_harness_config(
    cli: &Cli,
    defaults: &CliServerDefaults,
    resume_override: Option<String>,
) -> Result<HarnessConfig, String> {
    let repo_root = match &cli.repo {
        Some(path) => path.clone(),
        None => std::env::current_dir().map_err(|err| format!("failed to read cwd: {err}"))?,
    };

    let mut config = HarnessConfig::new(repo_root);
    config.server_url = cli.url.clone().or_else(|| defaults.server_url.clone());
    config.api_key = cli.api_key.clone().or_else(|| defaults.api_key.clone());
    config.home_dir = defaults.home_dir.clone();
    config.resume_session_id = resume_override.or_else(|| cli.resume.clone());
    config.allow_unsafe = cli.allow_unsafe;
    config.load_agents_md = !cli.no_agents_md;
    config.reasoning_effort = cli.reasoning_effort.clone();
    Ok(config)
}

fn write_line(out: &mut impl Write, line: &str) -> io::Result<()> {
    writeln!(out, "{line}")?;
    out.flush()
}

fn escape_json_controls(json: String) -> String {
    if !json.chars().any(|c| ('\u{7f}'..='\u{9f}').contains(&c)) {
        return json;
    }
    use std::fmt::Write as _;
    let mut escaped = String::with_capacity(json.len());
    for c in json.chars() {
        if ('\u{7f}'..='\u{9f}').contains(&c) {
            let _ = write!(escaped, "\\u{:04x}", c as u32);
        } else {
            escaped.push(c);
        }
    }
    escaped
}

fn emit_json_event<T: serde::Serialize>(
    event: &T,
    out: &mut impl Write,
    output_error: &OnceLock<String>,
    cancel_tx: &watch::Sender<bool>,
) {
    if output_error.get().is_some() {
        return;
    }
    if let Err(err) = serde_json::to_string(event)
        .map(escape_json_controls)
        .map_err(io::Error::from)
        .and_then(|line| write_line(out, &line))
    {
        let _ = output_error.set(err.to_string());
        let _ = cancel_tx.send(true);
    }
}

fn terminal_safe(text: &str) -> String {
    let mut safe = crate::tools::strip_ansi(text);
    safe.retain(|c| matches!(c, '\n' | '\t') || !c.is_control());
    safe
}

fn write_final_text(out: &mut impl Write, text: &str, is_terminal: bool) -> io::Result<()> {
    if is_terminal {
        write_line(out, &terminal_safe(text))
    } else {
        write_line(out, text)
    }
}

fn report_error(out: &mut impl Write, message: std::fmt::Arguments<'_>) {
    let _ = writeln!(out, "flare code: {message}");
}

fn exec_exit_code_with(
    err_out: &mut impl Write,
    output_error: Option<&str>,
    cancelled: bool,
    denied_unsafe_action: bool,
) -> ExitCode {
    if let Some(err) = output_error {
        report_error(err_out, format_args!("failed to write output: {err}"));
        ExitCode::from(1)
    } else if cancelled {
        report_error(err_out, format_args!("turn cancelled"));
        ExitCode::from(130)
    } else if denied_unsafe_action {
        report_error(
            err_out,
            format_args!("unsafe action denied (pass --allow-unsafe to allow automatically)"),
        );
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}

fn exec_exit_code(
    output_error: Option<&str>,
    cancelled: bool,
    denied_unsafe_action: bool,
) -> ExitCode {
    exec_exit_code_with(
        &mut io::stderr().lock(),
        output_error,
        cancelled,
        denied_unsafe_action,
    )
}

async fn forward_interrupts<N, F>(
    mut next_interrupt: N,
    cancel_tx: Arc<watch::Sender<bool>>,
    force_exit: F,
) where
    N: AsyncFnMut() -> io::Result<()>,
    F: FnOnce(),
{
    if next_interrupt().await.is_err() {
        return;
    }
    let _ = cancel_tx.send(true);
    if next_interrupt().await.is_ok() {
        force_exit();
    }
}

async fn run_exec(cli: &Cli, defaults: &CliServerDefaults, args: &ExecArgs) -> ExitCode {
    let answer_format = if let Some(schema_path) = &args.output_schema {
        match fs::read_to_string(schema_path) {
            Ok(text) => AnswerFormat::JsonSchema(text),
            Err(err) => {
                report_error(
                    &mut io::stderr().lock(),
                    format_args!(
                        "failed to read --output-schema {}: {err}",
                        schema_path.display()
                    ),
                );
                return ExitCode::from(2);
            }
        }
    } else if let Some(lark_path) = &args.output_lark {
        match fs::read_to_string(lark_path) {
            Ok(text) => AnswerFormat::Lark(text),
            Err(err) => {
                report_error(
                    &mut io::stderr().lock(),
                    format_args!(
                        "failed to read --output-lark {}: {err}",
                        lark_path.display()
                    ),
                );
                return ExitCode::from(2);
            }
        }
    } else {
        AnswerFormat::None
    };

    let config = match build_harness_config(cli, defaults, args.resume.clone()) {
        Ok(cfg) => cfg,
        Err(err) => {
            report_error(&mut io::stderr().lock(), format_args!("{err}"));
            return ExitCode::from(1);
        }
    };

    let mut session = match AgentSession::connect(config).await {
        Ok(session) => session,
        Err(err) => {
            report_error(&mut io::stderr().lock(), format_args!("{err}"));
            return ExitCode::from(1);
        }
    };

    let (cancel_tx, cancel_rx) = watch::channel(false);
    let cancel_tx = Arc::new(cancel_tx);
    let interrupts = tokio::spawn(forward_interrupts(
        tokio::signal::ctrl_c,
        Arc::clone(&cancel_tx),
        || std::process::exit(130),
    ));

    let output_error = Arc::new(OnceLock::new());
    let event_error = Arc::clone(&output_error);
    let emit_json = args.json;
    let approval: &dyn crate::ApprovalHandler = if cli.allow_unsafe {
        &AutoAllowApproval
    } else {
        &AutoDenyApproval
    };

    let outcome = session
        .run_turn(
            &args.prompt,
            answer_format,
            cancel_rx,
            move |event| {
                if emit_json {
                    emit_json_event(&event, &mut io::stdout().lock(), &event_error, &cancel_tx);
                }
            },
            approval,
        )
        .await;

    let code = match outcome {
        Ok(result) => {
            if !emit_json && !result.text.is_empty() {
                let stdout = io::stdout();
                if let Err(err) =
                    write_final_text(&mut stdout.lock(), &result.text, stdout.is_terminal())
                {
                    let _ = output_error.set(err.to_string());
                }
            }
            exec_exit_code(
                output_error.get().map(String::as_str),
                result.cancelled,
                result.denied_unsafe_action,
            )
        }
        Err(err) => {
            let mut stderr = io::stderr().lock();
            report_error(&mut stderr, format_args!("{err}"));
            if let Some(err) = output_error.get() {
                report_error(&mut stderr, format_args!("failed to write output: {err}"));
            }
            ExitCode::from(1)
        }
    };
    interrupts.abort();
    code
}

async fn run_interactive(cli: &Cli, defaults: &CliServerDefaults) -> ExitCode {
    let mut config = match build_harness_config(cli, defaults, None) {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("flare code: {err}");
            return ExitCode::from(1);
        }
    };
    // Saved interactive TUI preferences fill defaults while explicit CLI flags win.
    let home_dir = defaults.home_dir.as_deref();
    let mut prefs = TuiPreferences::load_default(home_dir);
    if !cli.allow_unsafe && prefs.auto_approve_all {
        config.allow_unsafe = true;
    }
    if !cli.no_agents_md && !prefs.load_agents_md {
        config.load_agents_md = false;
    }
    config.compaction_threshold = prefs.clamped_compaction_threshold();

    let explicit_server = config
        .server_url
        .as_deref()
        .map(str::trim)
        .is_some_and(|s| !s.is_empty());
    let mut discovered_name: Option<String> = None;

    if !explicit_server {
        let discovered =
            discover_servers(config.api_key.as_deref(), DEFAULT_MDNS_DISCOVERY_TIMEOUT).await;
        match select_startup_server(
            &discovered,
            prefs.last_server_url.as_deref(),
            prefs.last_server_name.as_deref(),
            prefs.last_server_model.as_deref(),
        ) {
            StartupServerSelection::Selected(srv) => {
                config.server_url = Some(srv.url);
                discovered_name = Some(srv.name);
            }
            StartupServerSelection::Multiple(servers) => {
                match tui::run_startup_server_picker(
                    servers,
                    prefs.palette(),
                    config.api_key.clone(),
                )
                .await
                {
                    Ok(Some(chosen)) => {
                        config.server_url = Some(chosen.url);
                        discovered_name = Some(chosen.name);
                    }
                    Ok(None) => return ExitCode::SUCCESS,
                    Err(err) => {
                        eprintln!("flare code: {err}");
                        return ExitCode::from(1);
                    }
                }
            }
            StartupServerSelection::NoneFound => {
                eprintln!(
                    "flare code: no {AI_GATEWAY_SERVICE_TYPE} services were found via mDNS; pass --url <URL>"
                );
                return ExitCode::from(1);
            }
        }
    }

    // The interactive session takes a resumed session's stored record from disk and resolves its
    // server continuation from the TUI, so the transcript is on screen before any server work.
    let session = match AgentSession::connect_deferred(config).await {
        Ok(session) => session,
        Err(err) => {
            eprintln!("flare code: {err}");
            return ExitCode::from(1);
        }
    };

    // Remember the connected `(server, model)` when selected via discovery so future runs
    // reconnect straight to it as long as that server is still advertising the same model.
    if !explicit_server {
        prefs.last_server_url = Some(session.client().base_url().to_owned());
        prefs.last_server_name = discovered_name;
        prefs.last_server_model = Some(session.capabilities().model_id.clone());
        let _ = prefs.save_default(home_dir);
    }

    match tui::run_tui(session, cli.prompt.clone(), defaults.home_dir.clone()).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("flare code: {err}");
            ExitCode::from(1)
        }
    }
}

/// Builds the full `argv` passed to `flare code`, prepending `"flare code"`.
pub fn build_subcommand_argv(args: &[OsString]) -> Vec<OsString> {
    let mut argv = Vec::with_capacity(args.len() + 1);
    argv.push(OsString::from("flare code"));
    argv.extend(args.iter().cloned());
    argv
}

/// Executes `flare code` in-process using server defaults already resolved by `flare-cli`.
pub fn run_for_flare_cli(defaults: CliServerDefaults, args: &[OsString]) -> ExitCode {
    let argv = build_subcommand_argv(args);
    run_from_args_with_defaults(argv, defaults)
}

/// Parses CLI arguments and runs the interactive TUI or `exec` subcommand on a Tokio runtime.
pub fn run_from_args<I, T>(args: I) -> ExitCode
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    run_from_args_with_defaults(args, CliServerDefaults::default())
}

fn run_from_args_with_defaults<I, T>(args: I, defaults: CliServerDefaults) -> ExitCode
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let cli = Cli::parse_from(args);
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            report_error(
                &mut io::stderr().lock(),
                format_args!("failed to start async runtime: {err}"),
            );
            return ExitCode::from(1);
        }
    };
    runtime.block_on(async move {
        match &cli.command {
            Some(Commands::Exec(args)) => run_exec(&cli, &defaults, args).await,
            None => run_interactive(&cli, &defaults).await,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    enum FailOn {
        Write,
        Flush,
    }

    impl Write for FailOn {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            match self {
                Self::Write => Err(io::Error::other("write failed")),
                Self::Flush => Ok(buf.len()),
            }
        }

        fn flush(&mut self) -> io::Result<()> {
            match self {
                Self::Write => Ok(()),
                Self::Flush => Err(io::Error::other("flush failed")),
            }
        }
    }

    #[test]
    fn write_line_propagates_write_and_flush_errors() {
        for (mut out, expected) in [
            (FailOn::Write, "write failed"),
            (FailOn::Flush, "flush failed"),
        ] {
            assert_eq!(
                write_line(&mut out, "answer").unwrap_err().to_string(),
                expected
            );
        }
        #[cfg(unix)]
        if let Ok(mut full) = fs::OpenOptions::new().write(true).open("/dev/full") {
            assert!(write_line(&mut full, "answer").is_err());
        }
    }

    #[test]
    fn emit_json_event_records_first_error_and_signals_cancel() {
        let (cancel_tx, cancel_rx) = watch::channel(false);
        let error = OnceLock::new();
        let mut out = Vec::new();
        let raw_c1 = "a\u{7f}\u{9b}2J\u{9d}52;c;YWJj\u{9c}b";
        emit_json_event(&raw_c1, &mut out, &error, &cancel_tx);
        let line = std::str::from_utf8(&out).unwrap();
        assert!(line.contains("\\u007f"), "{line}");
        assert!(line.contains("\\u009b"), "{line}");
        assert!(line.contains("\\u009d"), "{line}");
        assert!(line.contains("\\u009c"), "{line}");
        assert!(!line.chars().any(|c| ('\u{7f}'..='\u{9f}').contains(&c)));
        assert_eq!(serde_json::from_str::<String>(line.trim()).unwrap(), raw_c1);
        assert!(error.get().is_none());
        assert!(!*cancel_rx.borrow());

        out.clear();
        emit_json_event(&"start", &mut out, &error, &cancel_tx);
        assert_eq!(out, b"\"start\"\n");
        assert!(error.get().is_none());
        assert!(!*cancel_rx.borrow());

        let invalid = std::collections::BTreeMap::from([((1, 2), true)]);
        emit_json_event(&invalid, &mut out, &error, &cancel_tx);
        let first = serde_json::to_string(&invalid).unwrap_err().to_string();
        assert_eq!(error.get(), Some(&first));
        assert!(*cancel_rx.borrow());
        emit_json_event(&"later", &mut out, &error, &cancel_tx);
        assert_eq!(out, b"\"start\"\n");
        assert_eq!(error.get(), Some(&first));

        for (mut writer, expected) in [
            (FailOn::Write, "write failed"),
            (FailOn::Flush, "flush failed"),
        ] {
            let (cancel_tx, cancel_rx) = watch::channel(false);
            let error = OnceLock::new();
            emit_json_event(&"event", &mut writer, &error, &cancel_tx);
            assert_eq!(error.get().unwrap(), expected);
            assert!(*cancel_rx.borrow());
            emit_json_event(&invalid, &mut out, &error, &cancel_tx);
            assert_eq!(error.get().unwrap(), expected);
        }
    }

    #[test]
    fn terminal_safe_strips_ansi_and_control_sequences_while_piped_output_is_exact() {
        let text = concat!(
            "\x1b[31mred\x1b[0m\x1b]52;c;YWJj\x07\x1b]0;title\x1b\\",
            "\r\n\t\u{9b}2J\u{9d}\x00\x07\x08\x7f\n\u{96ea}\u{1f600}",
        );
        let safe = "red\n\t2J\n\u{96ea}\u{1f600}";
        assert_eq!(terminal_safe(text), safe);
        assert_eq!(terminal_safe("ok\x1b"), "ok");
        assert_eq!(terminal_safe("ok\x1b[12"), "ok");
        assert_eq!(terminal_safe("before\x1b]0;title"), "before");
        for (is_terminal, expected) in [(true, safe), (false, text)] {
            let mut out = Vec::new();
            write_final_text(&mut out, text, is_terminal).unwrap();
            assert_eq!(out, format!("{expected}\n").as_bytes());
        }
    }

    #[tokio::test]
    async fn forward_interrupts_cancels_first_and_forces_exit_on_second() {
        use std::cell::Cell;
        use tokio::sync::mpsc;

        for (first_ok, second_ok) in [(true, true), (false, false), (true, false)] {
            let (tx, mut rx) = mpsc::channel(1);
            let (cancel_tx, cancel_rx) = watch::channel(false);
            let exits = Cell::new(0usize);
            let mut interrupts = std::pin::pin!(forward_interrupts(
                async || rx.recv().await.unwrap(),
                Arc::new(cancel_tx),
                || exits.set(exits.get() + 1),
            ));
            let failure = || Err(io::Error::other("signal failed"));
            if first_ok {
                tx.send(Ok(())).await.unwrap();
                assert!(futures_util::poll!(&mut interrupts).is_pending());
                assert!(*cancel_rx.borrow());
                assert_eq!(exits.get(), 0);
                tx.send(if second_ok { Ok(()) } else { failure() })
                    .await
                    .unwrap();
            } else {
                tx.send(failure()).await.unwrap();
            }
            drop(tx);
            interrupts.await;
            assert_eq!(*cancel_rx.borrow(), first_ok);
            assert_eq!(exits.get(), usize::from(second_ok));
        }
    }

    #[test]
    fn exec_exit_code_prioritizes_output_error_over_cancel_and_success() {
        let failed = Some("broken pipe");
        for (err, cancelled, denied, expected) in [
            (failed, true, true, ExitCode::from(1)),
            (failed, true, false, ExitCode::from(1)),
            (failed, false, true, ExitCode::from(1)),
            (failed, false, false, ExitCode::from(1)),
            (None, true, true, ExitCode::from(130)),
            (None, true, false, ExitCode::from(130)),
            (None, false, true, ExitCode::from(1)),
            (None, false, false, ExitCode::SUCCESS),
        ] {
            let mut buf = Vec::new();
            assert_eq!(
                exec_exit_code_with(&mut buf, err, cancelled, denied),
                expected
            );
            // A broken stderr pipe (e.g. 2>&1 | head -1) must not panic and exit 101.
            assert_eq!(
                exec_exit_code_with(&mut FailOn::Write, err, cancelled, denied),
                expected
            );
        }
    }

    #[test]
    fn clap_accepts_tui_and_exec_subcommand_flags() {
        let tui_cli = Cli::try_parse_from([
            "flare code",
            "--url",
            "http://127.0.0.1:8000",
            "--resume",
            "s-123",
            "Inspect lib.rs",
        ])
        .expect("parse TUI args");
        assert_eq!(tui_cli.url.as_deref(), Some("http://127.0.0.1:8000"));
        assert_eq!(tui_cli.resume.as_deref(), Some("s-123"));
        assert_eq!(tui_cli.prompt.as_deref(), Some("Inspect lib.rs"));

        let exec_cli = Cli::try_parse_from([
            "flare code",
            "exec",
            "--json",
            "--output-schema",
            "schema.json",
            "--allow-unsafe",
            "Fix tests",
        ])
        .expect("parse exec args");
        assert!(exec_cli.allow_unsafe);
        match exec_cli.command {
            Some(Commands::Exec(args)) => {
                assert!(args.json);
                assert_eq!(args.output_schema.as_deref(), Some(Path::new("schema.json")));
                assert_eq!(args.prompt, "Fix tests");
            }
            other => panic!("expected Exec subcommand, got {other:?}"),
        }
    }

    #[test]
    fn build_subcommand_argv_prepends_name_and_preserves_trailing_args() {
        let argv = build_subcommand_argv(&[
            OsString::from("exec"),
            OsString::from("--json"),
            OsString::from("hello"),
        ]);
        let parsed = Cli::try_parse_from(&argv).expect("parse forwarded flare code argv");
        match parsed.command {
            Some(Commands::Exec(args)) => {
                assert!(args.json);
                assert_eq!(args.prompt, "hello");
            }
            other => panic!("expected Exec subcommand, got {other:?}"),
        }
    }

    #[test]
    fn resolved_defaults_fill_missing_cli_flags_while_explicit_flags_win() {
        let defaults = CliServerDefaults {
            server_url: Some("http://127.0.0.1:8123".into()),
            api_key: Some("cfg-secret".into()),
            home_dir: Some(PathBuf::from("/tmp/flare-home")),
        };

        let inherited_cli =
            Cli::try_parse_from(["flare code", "--repo", "/tmp/repo", "Inspect lib.rs"])
                .expect("parse inherited args");
        let inherited_cfg = build_harness_config(&inherited_cli, &defaults, None).unwrap();
        assert_eq!(
            inherited_cfg.server_url.as_deref(),
            Some("http://127.0.0.1:8123")
        );
        assert_eq!(inherited_cfg.api_key.as_deref(), Some("cfg-secret"));

        let explicit_cli = Cli::try_parse_from([
            "flare code",
            "--repo",
            "/tmp/repo",
            "--url",
            "http://127.0.0.1:9000",
            "--api-key",
            "cli-secret",
            "Inspect lib.rs",
        ])
        .expect("parse explicit args");
        let explicit_cfg = build_harness_config(&explicit_cli, &defaults, None).unwrap();
        assert_eq!(
            explicit_cfg.server_url.as_deref(),
            Some("http://127.0.0.1:9000")
        );
        assert_eq!(explicit_cfg.api_key.as_deref(), Some("cli-secret"));
    }

    #[test]
    fn no_agents_md_flag_disables_repository_guidance_loading() {
        let defaults = CliServerDefaults::default();
        let default_cli =
            Cli::try_parse_from(["flare code", "--repo", "/tmp/repo", "Inspect lib.rs"])
                .expect("parse default args");
        let default_cfg = build_harness_config(&default_cli, &defaults, None).unwrap();
        assert!(default_cfg.load_agents_md);

        let opt_out_cli = Cli::try_parse_from([
            "flare code",
            "--repo",
            "/tmp/repo",
            "--no-agents-md",
            "Inspect lib.rs",
        ])
        .expect("parse opt-out args");
        let opt_out_cfg = build_harness_config(&opt_out_cli, &defaults, None).unwrap();
        assert!(!opt_out_cfg.load_agents_md);
    }
}
