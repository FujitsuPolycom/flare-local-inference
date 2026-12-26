/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! `flare parallax`: live terminal monitor for Parallax and persistent-worker telemetry.

use std::{
    io::{self, IsTerminal},
    sync::atomic::Ordering,
    time::{Duration, Instant},
};

use flare_helios::server::view::{
    BACKGROUND, CYAN, GOLD, GREEN, MUTED, TEXT, WorkerTelemetryResponse, WorkerView, crossterm,
    ratatui,
};

use crossterm::{
    cursor::{Hide, Show},
    event::{self, Event, KeyCode, KeyEventKind, KeyModifiers},
    execute,
    terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode},
};
use ratatui::{
    Frame, Terminal,
    backend::CrosstermBackend,
    layout::{Constraint, Layout},
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Paragraph},
};

use crate::cli::ParallaxArgs;

struct Screen;

impl Drop for Screen {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(io::stderr(), Show, LeaveAlternateScreen);
    }
}

#[derive(Clone, Debug, PartialEq)]
enum PollStatus {
    Connecting,
    Live { uptime_secs: f64 },
    NoWorker,
    Error(String),
}

#[derive(Clone, Debug, PartialEq)]
enum PollOutcome {
    Snapshot(WorkerTelemetryResponse),
    NoWorker,
    Error(String),
}

fn strip_control_chars(mut text: String) -> String {
    text.retain(|c| !c.is_control());
    text
}

pub(crate) fn endpoint_url(base_url: &str) -> String {
    let trimmed = base_url.trim();
    let without_fragment = trimmed.split_once('#').map_or(trimmed, |(before, _)| before);
    let (path, query) =
        without_fragment.split_at(without_fragment.find('?').unwrap_or(without_fragment.len()));
    let path = path.trim_end_matches('/');
    let host_and_path = path.split_once("://").map_or(path, |(_, rest)| rest);
    let suffix = if host_and_path.ends_with("/v1/worker") {
        ""
    } else if host_and_path.ends_with("/v1") {
        "/worker"
    } else {
        "/v1/worker"
    };
    format!("{path}{suffix}{query}")
}

fn http_client(timeout_secs: u64) -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(timeout_secs)))
        .build()
        .into()
}

fn poll_endpoint(client: &ureq::Agent, endpoint: &str) -> PollOutcome {
    match client.get(endpoint).call() {
        Ok(response) if !response.status().is_success() => {
            PollOutcome::Error(format!("HTTP {}", response.status()))
        }
        Ok(mut response) => match response.body_mut().read_to_string() {
            Ok(body) => match serde_json::from_str::<WorkerTelemetryResponse>(&body) {
                Ok(mut parsed) => {
                    parsed.name = strip_control_chars(parsed.name);
                    PollOutcome::Snapshot(parsed)
                }
                Err(error) => {
                    PollOutcome::Error(strip_control_chars(format!("invalid JSON: {error}")))
                }
            },
            Err(error) => PollOutcome::Error(strip_control_chars(error.to_string())),
        },
        Err(ureq::Error::StatusCode(404)) => PollOutcome::NoWorker,
        Err(error) => PollOutcome::Error(strip_control_chars(error.to_string())),
    }
}

/// Runs `poll` once `interval` has passed since the previous poll completed, anchoring
/// `last_poll` and the returned sample timestamp to request completion.
fn poll_if_due<T>(
    last_poll: &mut Option<Instant>,
    interval: Duration,
    poll: impl FnOnce() -> T,
) -> Option<(Instant, T)> {
    if last_poll.is_some_and(|prev| prev.elapsed() < interval) {
        return None;
    }
    let outcome = poll();
    let completed = Instant::now();
    *last_poll = Some(completed);
    Some((completed, outcome))
}

fn poll_wait(last_poll: Option<Instant>, now: Instant, interval: Duration) -> Duration {
    const MAX_EVENT_WAIT: Duration = Duration::from_millis(60);
    match last_poll {
        Some(prev) => interval
            .saturating_sub(now.saturating_duration_since(prev))
            .min(MAX_EVENT_WAIT),
        None => MAX_EVENT_WAIT,
    }
}

fn draw(
    frame: &mut Frame<'_>,
    base_url: &str,
    elapsed: Duration,
    status: &PollStatus,
    view: &WorkerView,
) {
    let area = frame.area();
    frame.render_widget(
        Block::default().style(Style::default().bg(BACKGROUND).fg(TEXT)),
        area,
    );
    let rows = Layout::vertical([Constraint::Length(1), Constraint::Min(0)]).split(area);
    let age = elapsed.as_secs();
    let (badge, badge_color) = match status {
        PollStatus::Connecting => ("● CONNECTING".into(), CYAN),
        PollStatus::Live { .. } => ("● LIVE".into(), GREEN),
        PollStatus::NoWorker => ("● NO WORKER".into(), GOLD),
        PollStatus::Error(err) => (
            format!("\u{25cf} RECONNECTING ({})", strip_control_chars(err.clone())),
            GOLD,
        ),
    };
    let uptime_str = match status {
        PollStatus::Live { uptime_secs } if (0.0..u64::MAX as f64).contains(uptime_secs) => {
            let up = *uptime_secs as u64;
            format!("  up {:02}:{:02}:{:02}", up / 3600, up / 60 % 60, up % 60)
        }
        _ => String::new(),
    };
    let display_url = strip_control_chars(base_url.to_owned());
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(
                " FLARE ",
                Style::default()
                    .fg(BACKGROUND)
                    .bg(CYAN)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(" / PARALLAX  ", Style::default().fg(CYAN)),
            Span::styled(badge, Style::default().fg(badge_color)),
            Span::styled(
                format!(
                    "    {:02}:{:02}:{:02}{uptime_str}    {display_url}    [q] Quit",
                    age / 3600,
                    age / 60 % 60,
                    age % 60,
                ),
                Style::default().fg(MUTED),
            ),
        ])),
        rows[0],
    );

    if matches!(status, PollStatus::NoWorker) && !view.is_present() {
        frame.render_widget(
            Paragraph::new(vec![
                Line::default(),
                Line::from(Span::styled(
                    " Target server is reachable, but the loaded core has no persistent worker.",
                    Style::default().fg(GOLD),
                )),
                Line::from(Span::styled(
                    format!(" Endpoint: {}", strip_control_chars(endpoint_url(base_url))),
                    Style::default().fg(MUTED),
                )),
            ]),
            rows[1],
        );
        return;
    }

    view.render_full(frame, rows[1]);
}

pub fn run(args: ParallaxArgs) -> Result<(), Box<dyn std::error::Error>> {
    let base_url = args.url.trim().to_owned();
    let endpoint = endpoint_url(&base_url);
    let client = http_client(3);

    if args.json {
        return match poll_endpoint(&client, &endpoint) {
            PollOutcome::Snapshot(response) => {
                println!("{}", serde_json::to_string_pretty(&response)?);
                Ok(())
            }
            PollOutcome::NoWorker => {
                Err("no persistent worker is configured on the target server".into())
            }
            PollOutcome::Error(error) => Err(error.into()),
        };
    }

    if args.plain || !io::stderr().is_terminal() {
        return match poll_endpoint(&client, &endpoint) {
            PollOutcome::Snapshot(response) => {
                let now = Instant::now();
                let mut view = WorkerView::new(now);
                view.sample(now, Some(response.snapshot()));
                print!("{}", view.format_plain_summary());
                Ok(())
            }
            PollOutcome::NoWorker => {
                Err("no persistent worker is configured on the target server".into())
            }
            PollOutcome::Error(error) => Err(error.into()),
        };
    }

    #[cfg(unix)]
    // SAFETY: The handler only stores to the process-wide atomic stop flag.
    unsafe {
        libc::signal(libc::SIGINT, crate::stop as *const () as usize);
        libc::signal(libc::SIGTERM, crate::stop as *const () as usize);
    }

    enable_raw_mode()?;
    let _screen = Screen;
    execute!(io::stderr(), EnterAlternateScreen, Hide)?;
    let mut terminal = Terminal::new(CrosstermBackend::new(io::stderr()))?;
    terminal.clear()?;

    let poll_interval = Duration::from_millis(args.interval_ms);
    let start = Instant::now();
    let mut view = WorkerView::new(start);
    let mut status = PollStatus::Connecting;
    let mut last_poll: Option<Instant> = None;

    loop {
        if crate::STOP.load(Ordering::Relaxed) {
            break;
        }
        if let Some((sampled_at, outcome)) =
            poll_if_due(&mut last_poll, poll_interval, || {
                poll_endpoint(&client, &endpoint)
            })
        {
            match outcome {
                PollOutcome::Snapshot(response) => {
                    status = PollStatus::Live {
                        uptime_secs: response.uptime_secs,
                    };
                    view.sample(sampled_at, Some(response.snapshot()));
                }
                PollOutcome::NoWorker => {
                    status = PollStatus::NoWorker;
                    view.sample(sampled_at, None);
                }
                PollOutcome::Error(error) => {
                    status = PollStatus::Error(error);
                }
            }
        }

        let elapsed = start.elapsed();
        terminal.draw(|frame| draw(frame, &base_url, elapsed, &status, &view))?;

        let wait = poll_wait(last_poll, Instant::now(), poll_interval);
        if event::poll(wait)? {
            if let Event::Key(key) = event::read()? {
                if key.kind == KeyEventKind::Release {
                    continue;
                }
                match key.code {
                    KeyCode::Char('q' | 'Q') | KeyCode::Esc => break,
                    KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => break,
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use flare_helios::server::view::{PersistentWorkerSnapshot, WorkerState};
    use ratatui::backend::TestBackend;

    fn buffer_text(terminal: &Terminal<TestBackend>) -> String {
        terminal
            .backend()
            .buffer()
            .content
            .iter()
            .map(|c| c.symbol())
            .collect()
    }

    #[test]
    fn endpoint_url_normalizes_trailing_slashes_and_existing_path() {
        assert_eq!(
            endpoint_url("http://127.0.0.1:8000"),
            "http://127.0.0.1:8000/v1/worker"
        );
        assert_eq!(
            endpoint_url("http://127.0.0.1:8000/"),
            "http://127.0.0.1:8000/v1/worker"
        );
        assert_eq!(
            endpoint_url("http://127.0.0.1:8000/v1/worker/"),
            "http://127.0.0.1:8000/v1/worker"
        );
    }

    #[test]
    fn worker_endpoint_accepts_the_openai_api_base_url() {
        assert_eq!(
            endpoint_url("http://127.0.0.1:8000/v1"),
            "http://127.0.0.1:8000/v1/worker"
        );
        assert_eq!(
            endpoint_url("https://localhost/flare/v1/"),
            "https://localhost/flare/v1/worker"
        );
        assert_eq!(endpoint_url("http://v1"), "http://v1/v1/worker");
    }

    #[test]
    fn monitor_renders_live_mover_delta_rates_and_no_worker_state() {
        let start = Instant::now();
        let mut view = WorkerView::new(start);

        // No-worker state displays clear guidance.
        let mut terminal = Terminal::new(TestBackend::new(120, 30)).unwrap();
        terminal
            .draw(|frame| {
                draw(
                    frame,
                    "http://127.0.0.1:8000",
                    Duration::from_secs(5),
                    &PollStatus::NoWorker,
                    &view,
                )
            })
            .unwrap();
        let no_worker_text = buffer_text(&terminal);
        assert!(no_worker_text.contains("PARALLAX"));
        assert!(no_worker_text.contains("NO WORKER"));
        assert!(no_worker_text.contains("no persistent worker"));

        // Live mover updates render hit rate, swap rate, bandwidth, and last swapped expert.
        let first = PersistentWorkerSnapshot {
            name: "sm103_expert_mover".into(),
            worker_sm_count: 8,
            state: WorkerState::Running,
            counters: vec![20, 1_000_000_000, 0, 4, (1u64 << 32) | 5, 190, 10, 24],
        };
        let second = PersistentWorkerSnapshot {
            name: "sm103_expert_mover".into(),
            worker_sm_count: 8,
            state: WorkerState::Running,
            counters: vec![120, 4_000_000_000, 2, 11, (22u64 << 32) | 189, 1170, 30, 144],
        };
        view.sample(start, Some(first));
        view.sample(start + Duration::from_secs(2), Some(second));

        let rates = view.rates().mover.unwrap();
        assert!((rates.swaps_per_sec - 50.0).abs() < 1e-6);
        assert!((rates.bytes_per_sec - 1_500_000_000.0).abs() < 1e-3);
        assert!((rates.recent_hit_pct.unwrap() - 98.0).abs() < 1e-6);

        terminal
            .draw(|frame| {
                draw(
                    frame,
                    "http://127.0.0.1:8000",
                    Duration::from_secs(12),
                    &PollStatus::Live { uptime_secs: 65.0 },
                    &view,
                )
            })
            .unwrap();
        let live_text = buffer_text(&terminal);
        assert!(live_text.contains("PARALLAX"));
        assert!(live_text.contains("LIVE"));
        assert!(live_text.contains("sm103_expert_mover"));
        assert!(live_text.contains("8 SMs"));
        assert!(live_text.contains("L22:E189"));
        assert!(live_text.contains("1.50 GB/s"));
        assert!(live_text.contains("up 00:01:05"));
    }

    #[test]
    fn poll_endpoint_decodes_http_200_json_and_maps_http_404_to_no_worker() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let payload = WorkerTelemetryResponse {
            name: "sm103_expert_mover".into(),
            worker_sm_count: 8,
            state: WorkerState::Running,
            counters: vec![5, 1024, 0, 1, (4u64 << 32) | 12, 80, 20, 9],
            uptime_secs: 42.5,
            timestamp_ms: 1_700_000_000_000,
        };
        let body = serde_json::to_string(&payload).unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let body_clone = body.clone();
        let server = std::thread::spawn(move || {
            for response_bytes in [
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body_clone.len(),
                    body_clone
                ),
                "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}".to_owned(),
            ] {
                let (mut stream, _) = listener.accept().unwrap();
                let mut req = [0u8; 512];
                let _ = stream.read(&mut req);
                stream.write_all(response_bytes.as_bytes()).unwrap();
            }
        });

        let client = http_client(2);
        let url = endpoint_url(&format!("http://{addr}"));
        assert_eq!(poll_endpoint(&client, &url), PollOutcome::Snapshot(payload));
        assert_eq!(poll_endpoint(&client, &url), PollOutcome::NoWorker);
        server.join().unwrap();
    }

    #[test]
    fn endpoint_url_preserves_query_and_strips_fragment() {
        for (input, expected) in [
            ("http://h:8000?k=a", "http://h:8000/v1/worker?k=a"),
            ("http://h:8000/v1?k=a", "http://h:8000/v1/worker?k=a"),
            ("http://h:8000/v1/?k=a/", "http://h:8000/v1/worker?k=a/"),
            (
                "http://h:8000/v1/worker/?k=a#top",
                "http://h:8000/v1/worker?k=a",
            ),
            ("http://h:8000/#top", "http://h:8000/v1/worker"),
            (
                "http://h:8000?next=http://x/v1",
                "http://h:8000/v1/worker?next=http://x/v1",
            ),
        ] {
            assert_eq!(endpoint_url(input), expected, "{input}");
        }
    }

    #[test]
    fn poll_endpoint_handles_non_success_status_and_strips_remote_control_chars() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let mut payload = serde_json::to_value(WorkerTelemetryResponse {
            name: "mover\u{1b}]0;title\u{7}\u{9b}2J".into(),
            worker_sm_count: 8,
            state: WorkerState::Running,
            counters: vec![0; 8],
            uptime_secs: 1.0,
            timestamp_ms: 0,
        })
        .unwrap();
        let ok_body = payload.to_string();
        payload["state"] = "\u{1b}[2J".into();
        let bad_json_body = payload.to_string();

        let responses = [
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                ok_body.len(),
                ok_body
            ),
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                bad_json_body.len(),
                bad_json_body
            ),
            "HTTP/1.1 304 Not Modified\r\nConnection: close\r\n\r\n".to_owned(),
            "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                .to_owned(),
        ];

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            for response_bytes in responses {
                let (mut stream, _) = listener.accept().unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(2)))
                    .unwrap();
                let mut req_buf = Vec::new();
                let mut chunk = [0u8; 512];
                while !req_buf.windows(4).any(|w| w == b"\r\n\r\n") {
                    match stream.read(&mut chunk) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            req_buf.extend_from_slice(&chunk[..n]);
                            if req_buf.len() >= 8192 {
                                break;
                            }
                        }
                    }
                }
                stream.write_all(response_bytes.as_bytes()).unwrap();
            }
        });

        let client = http_client(2);
        let url = endpoint_url(&format!("http://{addr}"));

        let PollOutcome::Snapshot(snapshot) = poll_endpoint(&client, &url) else {
            panic!("expected snapshot");
        };
        assert_eq!(snapshot.name, "mover]0;title2J");

        let PollOutcome::Error(json_err) = poll_endpoint(&client, &url) else {
            panic!("expected JSON decode error");
        };
        assert!(json_err.contains("invalid JSON"), "got: {json_err}");
        assert!(!json_err.chars().any(char::is_control), "got: {json_err:?}");

        let PollOutcome::Error(not_mod_err) = poll_endpoint(&client, &url) else {
            panic!("expected 304 HTTP error");
        };
        assert!(not_mod_err.contains("304"), "got: {not_mod_err}");
        assert!(!not_mod_err.contains("invalid JSON"), "got: {not_mod_err}");

        let PollOutcome::Error(server_err) = poll_endpoint(&client, &url) else {
            panic!("expected 500 HTTP error");
        };
        assert!(server_err.contains("500"), "got: {server_err}");

        server.join().unwrap();
    }

    #[test]
    fn monitor_omits_invalid_uptime_and_sanitizes_header_controls() {
        let view = WorkerView::new(Instant::now());
        for uptime_secs in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e30] {
            let mut terminal = Terminal::new(TestBackend::new(120, 30)).unwrap();
            terminal
                .draw(|frame| {
                    draw(
                        frame,
                        "http://localhost",
                        Duration::ZERO,
                        &PollStatus::Live { uptime_secs },
                        &view,
                    )
                })
                .unwrap();
            let text = buffer_text(&terminal);
            assert!(text.contains("LIVE"));
            assert!(!text.contains("  up "), "unexpected uptime for {uptime_secs}");
        }

        let mut terminal = Terminal::new(TestBackend::new(120, 30)).unwrap();
        terminal
            .draw(|frame| {
                draw(
                    frame,
                    "http://localhost\n\x1b[2J",
                    Duration::ZERO,
                    &PollStatus::Error("bad\n\x1b[31merr".into()),
                    &view,
                )
            })
            .unwrap();
        let text = buffer_text(&terminal);
        assert!(text.contains("RECONNECTING (bad[31merr)"));
        assert!(!text.chars().any(char::is_control));
    }

    #[test]
    fn poll_scheduling_anchors_to_completion_and_bounds_event_wait() {
        let delay = Duration::from_millis(20);
        let interval = Duration::from_secs(3600);
        let mut last_poll = None;
        let started = Instant::now();

        let (sampled_at, ()) =
            poll_if_due(&mut last_poll, interval, || std::thread::sleep(delay)).unwrap();
        assert!(sampled_at >= started + delay);
        assert_eq!(last_poll, Some(sampled_at));
        assert!(poll_if_due(&mut last_poll, interval, || ()).is_none());

        let base = Instant::now();
        let interval = Duration::from_millis(500);
        for (elapsed_ms, expected_ms) in [
            (0, 60),
            (60, 60),
            (450, 50),
            (499, 1),
            (500, 0),
            (600, 0),
        ] {
            assert_eq!(
                poll_wait(Some(base), base + Duration::from_millis(elapsed_ms), interval),
                Duration::from_millis(expected_ms),
            );
        }
        assert_eq!(poll_wait(None, base, interval), Duration::from_millis(60));
    }
}
