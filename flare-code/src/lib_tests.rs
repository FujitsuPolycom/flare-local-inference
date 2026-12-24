/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use crate::proto::{
    AppendResponse, ContinuationInfo, DeleteContinuationRequest, DeleteContinuationResponse,
    GetCapabilitiesRequest, GetContinuationRequest, ReasoningDelta, SessionServerEvent, TextDelta,
    ToolCallDelta, ToolChoiceMode, TurnCompleted, TurnStarted,
    continuation_service_server::{ContinuationService, ContinuationServiceServer},
};
use futures_util::Stream;
use serde_json::json;
use std::{
    fs,
    net::SocketAddr,
    process::Command,
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering as AtomicOrdering},
    },
    time::Duration,
};
use tempfile::TempDir;
use tonic::{Request, Response, Status, Streaming, transport::Server};

type ServerStream =
    Pin<Box<dyn Stream<Item = Result<SessionServerEvent, Status>> + Send + 'static>>;

fn init_git_repo(dir: &Path) {
    let run = |args: &[&str]| {
        let out = Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .output()
            .expect("run git");
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    };
    run(&["init", "-q"]);
    run(&["config", "user.name", "Test"]);
    run(&["config", "user.email", "test@example.com"]);
    fs::write(
        dir.join("lib.rs"),
        "pub fn alpha() -> i32 {\n    1\n}\n\npub fn beta() -> i32 {\n    2\n}\n",
    )
    .unwrap();
    fs::write(
        dir.join("shared.rs"),
        "fn top() -> i32 { 1 }\n\nfn mid() -> i32 { 2 }\n\nfn bot() -> i32 { 3 }\n",
    )
    .unwrap();
    fs::write(dir.join("clash.rs"), "pub const X: i32 = 1;\n").unwrap();
    fs::write(dir.join("untouched.rs"), "pub const KEEP: bool = true;\n").unwrap();
    run(&["add", "-A"]);
    run(&["commit", "-q", "-m", "init"]);
}

async fn spawn_mock_service<S: ContinuationService + 'static>(
    svc: S,
) -> (SocketAddr, FlareClient, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let incoming = tokio_stream_from_listener(listener);
    let task = tokio::spawn(async move {
        let _ = Server::builder()
            .add_service(ContinuationServiceServer::new(svc))
            .serve_with_incoming(incoming)
            .await;
    });
    tokio::time::sleep(Duration::from_millis(20)).await;
    let client = FlareClient::connect(format!("http://{addr}"), None)
        .await
        .unwrap();
    (addr, client, task)
}

fn tokio_stream_from_listener(
    listener: tokio::net::TcpListener,
) -> impl Stream<Item = Result<tokio::net::TcpStream, std::io::Error>> {
    futures_util::stream::unfold(listener, |l| async move {
        match l.accept().await {
            Ok((stream, _)) => Some((Ok(stream), l)),
            Err(err) => Some((Err(err), l)),
        }
    })
}

fn cont_info(id: &str, parent: &str, tokens: u64) -> ContinuationInfo {
    ContinuationInfo {
        continuation_id: id.to_owned(),
        parent_continuation_id: parent.to_owned(),
        consumed_tokens: tokens,
        message_count: 1,
        created_unix_ms: 1,
        model_id: "mock-model".into(),
    }
}

fn extract_delta_text(start: &StartTurn) -> String {
    let mut out = String::new();
    for msg in &start.delta_messages {
        for part in &msg.parts {
            match &part.part {
                Some(message_part::Part::Text(t)) => {
                    out.push_str(t);
                    out.push('\n');
                }
                Some(message_part::Part::ToolResult(tr)) => {
                    out.push_str(&format!(
                        "[tool:{}:{} err={}] {}\n",
                        tr.id, tr.name, tr.is_error, tr.content
                    ));
                }
                _ => {}
            }
        }
    }
    out
}

fn active_fork_call_id(start: &StartTurn) -> Option<String> {
    for msg in &start.delta_messages {
        for part in &msg.parts {
            if let Some(message_part::Part::ToolResult(tr)) = &part.part
                && (tr.content.starts_with("ACTIVE READ-ONLY TRANSACTION")
                    || tr.content.starts_with("ACTIVE EDIT TRANSACTION")
                    || tr.content.starts_with("ACTIVE READ-ONLY AUDIT TRANSACTION"))
            {
                return Some(tr.id.clone());
            }
        }
    }
    None
}

fn allowed_tools(start: &StartTurn) -> Vec<&str> {
    start
        .tool_choice
        .as_ref()
        .filter(|tc| tc.mode == ToolChoiceMode::ToolChoiceAllowed as i32)
        .map(|tc| tc.allowed_tools.iter().map(String::as_str).collect())
        .unwrap_or_default()
}

fn send_tool_call_turn(
    tx: &mpsc::Sender<Result<SessionServerEvent, Status>>,
    cont_id: &str,
    calls: Vec<(u32, &str, &str, String)>,
    prompt_tokens: u64,
) {
    let _ = tx.try_send(Ok(SessionServerEvent {
        sequence: 1,
        event: Some(session_server_event::Event::Started(TurnStarted {
            turn_id: format!("t-{cont_id}"),
            prompt_tokens,
            reused_tokens: prompt_tokens / 2,
            speculative_grammar_active: true,
            parent_prefix_tokens: prompt_tokens / 2,
        })),
    }));
    let mut seq = 2u64;
    for (idx, id, name, args) in calls {
        let _ = tx.try_send(Ok(SessionServerEvent {
            sequence: seq,
            event: Some(session_server_event::Event::ToolCallDelta(ToolCallDelta {
                call_index: idx,
                id: id.to_owned(),
                name: name.to_owned(),
                arguments_delta: String::new(),
                completed: true,
                arguments_json: args,
            })),
        }));
        seq += 1;
    }
    let _ = tx.try_send(Ok(SessionServerEvent {
        sequence: seq,
        event: Some(session_server_event::Event::Completed(TurnCompleted {
            continuation: Some(cont_info(cont_id, "", prompt_tokens + 20)),
            finish_reason: "tool_calls".into(),
            prompt_tokens,
            reused_tokens: prompt_tokens / 2,
            output_tokens: 20,
            ttft_ms: 5,
            elapsed_ms: 10,
        })),
    }));
}

fn send_finish_turn(
    tx: &mpsc::Sender<Result<SessionServerEvent, Status>>,
    cont_id: &str,
    payload: serde_json::Value,
    prompt_tokens: u64,
) {
    send_tool_call_turn(
        tx,
        cont_id,
        vec![(0, "fin-0", "finish", payload.to_string())],
        prompt_tokens,
    );
}

fn send_text_turn(
    tx: &mpsc::Sender<Result<SessionServerEvent, Status>>,
    cont_id: &str,
    text: &str,
    prompt_tokens: u64,
) {
    let _ = tx.try_send(Ok(SessionServerEvent {
        sequence: 1,
        event: Some(session_server_event::Event::Started(TurnStarted {
            turn_id: format!("t-{cont_id}"),
            prompt_tokens,
            reused_tokens: prompt_tokens / 2,
            speculative_grammar_active: true,
            parent_prefix_tokens: prompt_tokens / 2,
        })),
    }));
    let _ = tx.try_send(Ok(SessionServerEvent {
        sequence: 2,
        event: Some(session_server_event::Event::TextDelta(TextDelta {
            text: text.to_owned(),
        })),
    }));
    let _ = tx.try_send(Ok(SessionServerEvent {
        sequence: 3,
        event: Some(session_server_event::Event::Completed(TurnCompleted {
            continuation: Some(cont_info(cont_id, "", prompt_tokens + 20)),
            finish_reason: "stop".into(),
            prompt_tokens,
            reused_tokens: prompt_tokens / 2,
            output_tokens: 20,
            ttft_ms: 5,
            elapsed_ms: 10,
        })),
    }));
}

#[tokio::test]
async fn parallel_explore_and_probe_fork_directly_from_trunk_with_exact_prefix_hydrate_pins_and_clean_up() {
    #[derive(Default)]
    struct State {
        created_tools: Vec<(String, Vec<String>, bool)>,
        deleted_ids: Vec<String>,
        trunk_fork_cont_id: Option<String>,
        worker_first_parents: Vec<(String, bool)>,
        main_tool_results_seen: Vec<String>,
        next_id: AtomicUsize,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let r = req.into_inner();
            let mut st = self.0.lock().unwrap();
            let seq = st.next_id.fetch_add(1, AtomicOrdering::Relaxed);
            let id = format!("base-{seq}");
            let names: Vec<String> = r.tools.iter().map(|t| t.name.clone()).collect();
            st.created_tools.push((id.clone(), names, r.prefill));
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            Ok(Response::new(cont_info(
                &req.into_inner().continuation_id,
                "",
                100,
            )))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            self.0
                .lock()
                .unwrap()
                .deleted_ids
                .push(req.into_inner().continuation_id);
            Ok(Response::new(DeleteContinuationResponse { deleted: true, ..Default::default() }))
        }

        async fn append(
            &self,
            req: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            let mut stream = req.into_inner();
            while let Some(Ok(_)) = stream.next().await {}
            let seq = self.0.lock().unwrap().next_id.fetch_add(1, AtomicOrdering::Relaxed);
            let id = format!("app-{seq}");
            Ok(Response::new(AppendResponse {
                continuation: Some(cont_info(&id, "", 120)),
                prompt_tokens: 120,
                reused_tokens: 100,
                elapsed_ms: 2,
            }))
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(16);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    // Every chained turn must inherit declared tools & salt from its parent.
                    assert!(
                        start.tools.is_empty(),
                        "chained StartTurn must not re-declare tools"
                    );
                    assert!(
                        start.cache_salt.is_empty(),
                        "chained StartTurn must inherit parent cache_salt"
                    );

                    let delta = extract_delta_text(&start);
                    let allowed = allowed_tools(&start);
                    let seq = state
                        .lock()
                        .unwrap()
                        .next_id
                        .fetch_add(1, AtomicOrdering::Relaxed);
                    let cont_id = format!("turn-{seq}");

                    if allowed == vec!["scout", "audit", "modify"] {
                        if delta.contains("Investigate alpha and beta") {
                            state.lock().unwrap().trunk_fork_cont_id = Some(cont_id.clone());
                            send_tool_call_turn(
                                &tx,
                                &cont_id,
                                vec![
                                    (
                                        0,
                                        "exp-1",
                                        "scout",
                                        json!({"question": "Where is alpha?"}).to_string(),
                                    ),
                                    (
                                        1,
                                        "exp-2",
                                        "scout",
                                        json!({"question": "Where is beta?"}).to_string(),
                                    ),
                                ],
                                200,
                            );
                        } else {
                            assert!(
                                start.require_exact_prefix,
                                "trunk tool-result round must require exact prefix"
                            );
                            state.lock().unwrap().main_tool_results_seen.push(delta);
                            send_text_turn(
                                &tx,
                                &cont_id,
                                "Alpha is at L1-L3, beta is at L5-L7.",
                                400,
                            );
                        }
                    } else if allowed == vec!["read", "grep", "shell", "finish"] {
                        assert!(
                            start.tool_choice.as_ref().unwrap().require_tool_call,
                            "worker turns must set require_tool_call=true"
                        );
                        match active_fork_call_id(&start).as_deref() {
                            Some("exp-1") => {
                                state.lock().unwrap().worker_first_parents.push((
                                    start.parent_continuation_id.clone(),
                                    start.require_exact_prefix,
                                ));
                                send_tool_call_turn(
                                    &tx,
                                    &cont_id,
                                    vec![(
                                        0,
                                        "r-alpha",
                                        "read",
                                        json!({"path": "lib.rs", "start_line": 1, "end_line": 3})
                                            .to_string(),
                                    )],
                                    150,
                                );
                            }
                            Some("exp-2") => {
                                state.lock().unwrap().worker_first_parents.push((
                                    start.parent_continuation_id.clone(),
                                    start.require_exact_prefix,
                                ));
                                send_tool_call_turn(
                                    &tx,
                                    &cont_id,
                                    vec![(
                                        0,
                                        "sh-beta",
                                        "shell",
                                        json!({"command": "grep -n beta lib.rs", "cwd": null, "timeout_seconds": 10}).to_string(),
                                    )],
                                    150,
                                );
                            }
                            _ if delta.contains("L1: pub fn alpha()") => {
                                assert!(start.require_exact_prefix);
                                // Include both a valid pin and an invalid `.git/HEAD` pin that harness must drop.
                                send_finish_turn(
                                    &tx,
                                    &cont_id,
                                    json!({
                                        "success": true,
                                        "summary": "alpha returns 1",
                                        "pins": [
                                            {"path": "lib.rs", "start_line": 1, "end_line": 3, "note": "alpha definition"},
                                            {"path": ".git/HEAD", "start_line": 1, "end_line": 1, "note": "forbidden"}
                                        ]
                                    }),
                                    180,
                                );
                            }
                            _ if delta.contains("Inspect shared.rs") => {
                                send_finish_turn(
                                    &tx,
                                    &cont_id,
                                    json!({
                                        "success": true,
                                        "summary": "shared.rs defines top/mid/bot",
                                        "pins": [
                                            {"path": "shared.rs", "start_line": 1, "end_line": 5, "note": "shared funcs"}
                                        ]
                                    }),
                                    140,
                                );
                            }
                            _ if delta.contains("beta")
                                || start.parent_continuation_id.starts_with("app-") =>
                            {
                                assert!(start.require_exact_prefix);
                                send_finish_turn(
                                    &tx,
                                    &cont_id,
                                    json!({
                                        "success": true,
                                        "summary": "beta returns 2",
                                        "pins": [
                                            {"path": "lib.rs", "start_line": 5, "end_line": 7, "note": "beta definition"}
                                        ]
                                    }),
                                    180,
                                );
                            }
                            _ => {
                                send_finish_turn(
                                    &tx,
                                    &cont_id,
                                    json!({"success": true, "summary": "fallback", "pins": []}),
                                    140,
                                );
                            }
                        }
                    } else {
                        panic!("unexpected allowed_tools: {allowed:?}");
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State::default()));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client).await.unwrap();
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    let mut events = Vec::new();
    let turn = session
        .run_turn(
            "Investigate alpha and beta",
            AnswerFormat::None,
            cancel_rx.clone(),
            |ev| events.push(ev),
            &AutoAllowApproval,
        )
        .await
        .unwrap();

    assert_eq!(turn.text, "Alpha is at L1-L3, beta is at L5-L7.");
    assert_eq!(turn.tool_cards.len(), 2);

    {
        let st = state.lock().unwrap();
        // Exactly ONE root continuation created with all 9 tools and prefill=true (no W_ro/W_rw!).
        assert_eq!(st.created_tools.len(), 1);
        assert_eq!(
            st.created_tools[0].1,
            vec![
                "scout", "audit", "modify", "read", "grep", "edit", "write", "shell", "finish"
            ]
        );
        assert!(st.created_tools[0].2);
        // Both parallel explore forks branched directly off the live trunk continuation with
        // require_exact_prefix=true!
        let trunk_fork_id = st.trunk_fork_cont_id.as_deref().unwrap();
        assert_eq!(st.worker_first_parents.len(), 2);
        assert_eq!(st.worker_first_parents[0], (trunk_fork_id.to_owned(), true));
        assert_eq!(st.worker_first_parents[1], (trunk_fork_id.to_owned(), true));

        // Hydrated verbatim lines from disk were injected into main tool results, and `.git/HEAD` was dropped.
        let combined_results = st.main_tool_results_seen.join("\n");
        assert!(combined_results.contains("L1: pub fn alpha() -> i32 {"));
        assert!(combined_results.contains("L5: pub fn beta() -> i32 {"));
        assert!(combined_results.contains("dropped 1 invalid/out-of-repo pin"));
        assert!(!combined_results.contains("refs/heads"));
        assert!(!st.deleted_ids.is_empty(), "worker continuations must be deleted");
    }

    // Live worker tool events streamed under the ForkStarted / ForkCompleted card.
    assert!(events.iter().any(|e| matches!(e, AgentEvent::ForkStarted { kind: ForkKind::Scout, .. })));
    assert!(events.iter().any(|e| matches!(e, AgentEvent::WorkerToolCall { name, .. } if name == "read")));
    assert!(events.iter().any(|e| matches!(e, AgentEvent::WorkerToolCall { name, .. } if name == "shell")));
    assert!(events.iter().any(|e| matches!(e, AgentEvent::ForkCompleted { kind: ForkKind::Scout, succeeded: 2, total: 2, .. })));

    // `/probe` runs read-only explore without mutating main trunk continuation ID.
    let trunk_before_probe = session.continuation_id().to_owned();
    let probe = session
        .run_probe("Inspect shared.rs", cancel_rx, &AutoAllowApproval)
        .await
        .unwrap();
    assert_eq!(session.continuation_id(), trunk_before_probe);
    assert!(probe.success);
    assert_eq!(probe.pins.len(), 1);
    assert!(probe.pins[0].snippet.contains("L1: fn top() -> i32 { 1 }"));

    server_task.abort();
}

#[tokio::test]
async fn parallel_modify_3way_merges_writes_conflict_markers_auto_pins_and_discards_failed_worker() {
    #[derive(Default)]
    struct State {
        next_id: AtomicUsize,
        created_count: usize,
        deleted_ids: Vec<String>,
        main_results: Vec<String>,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            _: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.created_count += 1;
            let seq = st.next_id.fetch_add(1, AtomicOrdering::Relaxed);
            Ok(Response::new(cont_info(&format!("base-{seq}"), "", 80)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            Ok(Response::new(cont_info(
                &req.into_inner().continuation_id,
                "",
                80,
            )))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            self.0
                .lock()
                .unwrap()
                .deleted_ids
                .push(req.into_inner().continuation_id);
            Ok(Response::new(DeleteContinuationResponse { deleted: true, ..Default::default() }))
        }

        async fn append(
            &self,
            req: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            let mut s = req.into_inner();
            while let Some(Ok(_)) = s.next().await {}
            let seq = self.0.lock().unwrap().next_id.fetch_add(1, AtomicOrdering::Relaxed);
            Ok(Response::new(AppendResponse {
                continuation: Some(cont_info(&format!("app-{seq}"), "", 90)),
                prompt_tokens: 90,
                reused_tokens: 80,
                elapsed_ms: 1,
            }))
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(16);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    let delta = extract_delta_text(&start);
                    let allowed = allowed_tools(&start);
                    let seq = state
                        .lock()
                        .unwrap()
                        .next_id
                        .fetch_add(1, AtomicOrdering::Relaxed);
                    let cont_id = format!("t-{seq}");

                    if allowed == vec!["scout", "audit", "modify"] {
                        if delta.contains("Run 3 parallel modifies") {
                            send_tool_call_turn(
                                &tx,
                                &cont_id,
                                vec![
                                    (0, "m1", "modify", json!({"task": "WORK_ONE"}).to_string()),
                                    (1, "m2", "modify", json!({"task": "WORK_TWO"}).to_string()),
                                    (2, "m3", "modify", json!({"task": "WORK_FAIL"}).to_string()),
                                ],
                                200,
                            );
                        } else {
                            state.lock().unwrap().main_results.push(delta);
                            send_text_turn(&tx, &cont_id, "Merged cleanly except clash.rs.", 500);
                        }
                    } else {
                        assert!(start.require_exact_prefix);
                        match active_fork_call_id(&start).as_deref() {
                            Some("m1") => {
                                send_tool_call_turn(
                                    &tx,
                                    &cont_id,
                                    vec![
                                        (0, "e1a", "edit", json!({"path": "shared.rs", "target": "fn top() -> i32 { 1 }", "replacement": "fn top() -> i32 { 10 }"}).to_string()),
                                        (1, "e1b", "edit", json!({"path": "clash.rs", "target": "1", "replacement": "100"}).to_string()),
                                        (2, "w1", "write", json!({"path": "a.txt", "content": "from-1\n"}).to_string()),
                                    ],
                                    120,
                                );
                            }
                            Some("m2") => {
                                send_tool_call_turn(
                                    &tx,
                                    &cont_id,
                                    vec![
                                        (0, "e2a", "edit", json!({"path": "shared.rs", "target": "fn bot() -> i32 { 3 }", "replacement": "fn bot() -> i32 { 30 }"}).to_string()),
                                        (1, "e2b", "edit", json!({"path": "clash.rs", "target": "1", "replacement": "200"}).to_string()),
                                        (2, "w2", "write", json!({"path": "b.txt", "content": "from-2\n"}).to_string()),
                                    ],
                                    120,
                                );
                            }
                            Some("m3") => {
                                send_tool_call_turn(
                                    &tx,
                                    &cont_id,
                                    vec![
                                        (0, "ef1", "edit", json!({"path": "untouched.rs", "target": "true", "replacement": "false"}).to_string()),
                                        (1, "wf1", "write", json!({"path": "bad.txt", "content": "must-not-apply\n"}).to_string()),
                                    ],
                                    120,
                                );
                            }
                            _ if delta.contains("wrote a.txt") => {
                                send_finish_turn(
                                    &tx,
                                    &cont_id,
                                    json!({
                                        "success": true,
                                        "summary": "Updated top and a.txt",
                                        "pins": [{"path": "shared.rs", "start_line": 1, "end_line": 1, "note": "updated top"}]
                                    }),
                                    150,
                                );
                            }
                            _ if delta.contains("wrote b.txt") => {
                                send_finish_turn(
                                    &tx,
                                    &cont_id,
                                    json!({
                                        "success": true,
                                        "summary": "Updated bot and b.txt",
                                        "pins": [{"path": "shared.rs", "start_line": 5, "end_line": 5, "note": "updated bot"}]
                                    }),
                                    150,
                                );
                            }
                            _ => {
                                // WORK_FAIL reports success: false after editing its isolated overlay.
                                send_finish_turn(
                                    &tx,
                                    &cont_id,
                                    json!({
                                        "success": false,
                                        "summary": "tests failed for WORK_FAIL",
                                        "pins": []
                                    }),
                                    150,
                                );
                            }
                        }
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State::default()));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    let turn = session
        .run_turn(
            "Run 3 parallel modifies",
            AnswerFormat::None,
            cancel_rx,
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .unwrap();

    assert_eq!(turn.text, "Merged cleanly except clash.rs.");
    // Disjoint files + clean 3-way merge on shared.rs applied cleanly!
    assert_eq!(fs::read_to_string(repo.path().join("a.txt")).unwrap(), "from-1\n");
    assert_eq!(fs::read_to_string(repo.path().join("b.txt")).unwrap(), "from-2\n");
    assert_eq!(
        fs::read_to_string(repo.path().join("shared.rs")).unwrap(),
        "fn top() -> i32 { 10 }\n\nfn mid() -> i32 { 2 }\n\nfn bot() -> i32 { 30 }\n"
    );
    // Conflict markers written to disk for clash.rs!
    let clash = fs::read_to_string(repo.path().join("clash.rs")).unwrap();
    assert!(clash.contains("<<<<<<< task 1") && clash.contains(">>>>>>> task 2"));
    // Failed worker contributed ZERO changes!
    assert_eq!(
        fs::read_to_string(repo.path().join("untouched.rs")).unwrap(),
        "pub const KEEP: bool = true;\n"
    );
    assert!(!repo.path().join("bad.txt").exists());

    // Main received conflict listing + auto-pinned conflict hunks from disk, with only 1 root continuation.
    let st = state.lock().unwrap();
    assert_eq!(st.created_count, 1);
    let seen = st.main_results.join("\n");
    assert!(seen.contains("Conflicts (standard conflict markers written to disk):"));
    assert!(seen.contains("clash.rs"));
    assert!(seen.contains("L1: <<<<<<< task 1"));
    assert!(seen.contains("0 file changes were applied"));
    assert!(!st.deleted_ids.is_empty());

    server_task.abort();
}

#[tokio::test]
async fn loop_guard_steer_rewind_fork_and_compaction_work_end_to_end() {
    #[derive(Default)]
    struct State {
        next_id: AtomicUsize,
        turns: Vec<StartTurn>,
        deleted_ids: Vec<String>,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 1000,
                max_concurrency: 4,
                strict_tools: false,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            _: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let seq = self.0.lock().unwrap().next_id.fetch_add(1, AtomicOrdering::Relaxed);
            Ok(Response::new(cont_info(&format!("c-{seq}"), "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            Ok(Response::new(cont_info(
                &req.into_inner().continuation_id,
                "",
                100,
            )))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            self.0
                .lock()
                .unwrap()
                .deleted_ids
                .push(req.into_inner().continuation_id);
            Ok(Response::new(DeleteContinuationResponse { deleted: true, ..Default::default() }))
        }

        async fn append(
            &self,
            req: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            let mut s = req.into_inner();
            while let Some(Ok(_)) = s.next().await {}
            let seq = self.0.lock().unwrap().next_id.fetch_add(1, AtomicOrdering::Relaxed);
            Ok(Response::new(AppendResponse {
                continuation: Some(cont_info(&format!("app-{seq}"), "", 110)),
                prompt_tokens: 110,
                reused_tokens: 100,
                elapsed_ms: 1,
            }))
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    let idx = {
                        let mut st = state.lock().unwrap();
                        let idx = st.turns.len();
                        st.turns.push(start.clone());
                        idx
                    };
                    let cont_id = format!("turn-c-{idx}");
                    let delta = extract_delta_text(&start);

                    if idx == 0 {
                        // Emit clean reasoning prefix followed by a 4x repeating 64-char chunk to trip LoopGuard.
                        let _ = tx.try_send(Ok(SessionServerEvent {
                            sequence: 1,
                            event: Some(session_server_event::Event::Started(TurnStarted {
                                turn_id: "loop-t0".into(),
                                prompt_tokens: 200,
                                reused_tokens: 100,
                                speculative_grammar_active: true,
                                parent_prefix_tokens: 100,
                            })),
                        }));
                        let clean = "I analyzed the config parser and verified the defaults carefully before answering. ";
                        let _ = tx.try_send(Ok(SessionServerEvent {
                            sequence: 2,
                            event: Some(session_server_event::Event::ReasoningDelta(
                                ReasoningDelta {
                                    text: clean.into(),
                                },
                            )),
                        }));
                        let repeated =
                            "Wait let me double check the exact same field name over again!! ";
                        for i in 0..5u64 {
                            let _ = tx.try_send(Ok(SessionServerEvent {
                                sequence: 3 + i,
                                event: Some(session_server_event::Event::ReasoningDelta(
                                    ReasoningDelta {
                                        text: repeated.into(),
                                    },
                                )),
                            }));
                        }
                        tokio::time::sleep(Duration::from_secs(2)).await;
                    } else if idx == 1 {
                        // Recovered turn after LoopGuard break (continue_final_message == "content");
                        // report 900 prompt tokens (>= 85% of 1000) to trigger compaction!
                        send_text_turn(&tx, &cont_id, "Recovered cleanly.", 900);
                    } else if delta.contains("Summarize our session so far") {
                        // Without strict grammars, compaction omits TOOL_CHOICE_ALLOWED and embeds
                        // the exact JSON schema in the user delta.
                        assert!(
                            delta.contains("[OUTPUT FORMAT]") && delta.contains("touched_files"),
                            "compaction prompt must carry the exact JSON schema: {delta:?}"
                        );
                        assert!(start.tool_choice.is_none());
                        send_text_turn(
                            &tx,
                            &cont_id,
                            &json!({
                                "goal": "Verify loop break and compaction",
                                "completed_edits": ["none"],
                                "open_issues": [],
                                "touched_files": []
                            })
                            .to_string(),
                            920,
                        );
                    } else if delta.contains("Steer me mid-turn") && !delta.contains("Use BTreeMap")
                    {
                        // Hold open briefly so steer arrives mid-stream.
                        let _ = tx.try_send(Ok(SessionServerEvent {
                            sequence: 1,
                            event: Some(session_server_event::Event::Started(TurnStarted {
                                turn_id: "steer-hold".into(),
                                prompt_tokens: 200,
                                reused_tokens: 100,
                                speculative_grammar_active: true,
                                parent_prefix_tokens: 100,
                            })),
                        }));
                        tokio::time::sleep(Duration::from_secs(2)).await;
                    } else {
                        send_text_turn(&tx, &cont_id, "Steered to BTreeMap.", 250);
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State::default()));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client).await.unwrap();
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    // 1. Turn 1 trips LoopGuard -> restarts with continue_final_message="content" -> compacts at 900/1000.
    let mut ev1 = Vec::new();
    let r1 = session
        .run_turn(
            "Explain defaults",
            AnswerFormat::None,
            cancel_rx.clone(),
            |ev| ev1.push(ev),
            &AutoAllowApproval,
        )
        .await
        .unwrap();
    assert_eq!(r1.text, "Recovered cleanly.");
    assert!(
        r1.reasoning
            .contains("I analyzed the config parser and verified the defaults carefully"),
        "recovered turn must preserve kept clean_reasoning in result.reasoning: {:?}",
        r1.reasoning
    );
    assert!(ev1.iter().any(|e| matches!(e, AgentEvent::LoopBroken { .. })));
    assert!(ev1.iter().any(|e| matches!(
        e,
        AgentEvent::ContextCompacted {
            before_tokens: 900,
            after_tokens: 100
        }
    )));
    {
        let st = state.lock().unwrap();
        assert_eq!(st.turns[1].continue_final_message, "content");
    }

    // 2. Turn 2 mid-stream steer.
    let steer = SteerChannel::new();
    let steer_bg = steer.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(40)).await;
        steer_bg.push("Use BTreeMap".into());
    });
    let mut ev2 = Vec::new();
    let r2 = session
        .run_turn_steerable(
            "Steer me mid-turn",
            AnswerFormat::None,
            cancel_rx,
            Some(steer),
            |ev| ev2.push(ev),
            &AutoAllowApproval,
        )
        .await
        .unwrap();
    assert_eq!(r2.text, "Steered to BTreeMap.");
    assert!(ev2.iter().any(|e| matches!(
        e,
        AgentEvent::Steered { message } if message == "Use BTreeMap"
    )));

    // 3. /fork shares continuation_id; /rewind restores git tree OID and earlier continuation.
    let forked = session.fork(Some("branch-a".into())).unwrap();
    assert_eq!(forked.continuation_id, session.continuation_id());
    assert_ne!(forked.session_id, session.session_id());

    fs::write(repo.path().join("clash.rs"), "pub const X: i32 = 777;\n").unwrap();
    let cp = session.rewind(Some(1)).await.unwrap();
    assert_eq!(cp.turn_index, 1);
    assert_eq!(
        fs::read_to_string(repo.path().join("clash.rs")).unwrap(),
        "pub const X: i32 = 1;\n"
    );

    server_task.abort();
}

/// Real bounded-LRU in-memory continuation table for mock gRPC tests so continuation eviction,
/// missing parents (`not_found`), and peak live residency are exercised accurately.
struct BoundedMockStore {
    max_entries: usize,
    tick: u64,
    next_id: usize,
    entries: BTreeMap<String, u64>,
    peak_live: usize,
    evicted_ids: Vec<String>,
    deleted_ids: Vec<String>,
    created_requests: Vec<CreateContinuationRequest>,
}

impl BoundedMockStore {
    fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            tick: 1,
            next_id: 1,
            entries: BTreeMap::new(),
            peak_live: 0,
            evicted_ids: Vec::new(),
            deleted_ids: Vec::new(),
            created_requests: Vec::new(),
        }
    }

    fn alloc_tick(&mut self) -> u64 {
        let t = self.tick;
        self.tick += 1;
        t
    }

    fn put(&mut self, prefix: &str) -> String {
        while self.entries.len() >= self.max_entries {
            let Some(oldest) = self
                .entries
                .iter()
                .min_by_key(|(_, tick)| *tick)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            self.entries.remove(&oldest);
            self.evicted_ids.push(oldest);
        }
        let id = format!("{prefix}-{}", self.next_id);
        self.next_id += 1;
        let t = self.alloc_tick();
        self.entries.insert(id.clone(), t);
        self.peak_live = self.peak_live.max(self.entries.len());
        id
    }

    fn get(&mut self, id: &str) -> bool {
        let t = self.alloc_tick();
        if let Some(entry_tick) = self.entries.get_mut(id) {
            *entry_tick = t;
            true
        } else {
            false
        }
    }

    fn delete(&mut self, id: &str) -> bool {
        if self.entries.remove(id).is_some() {
            self.deleted_ids.push(id.to_owned());
            true
        } else {
            false
        }
    }

    fn wipe_all(&mut self) {
        self.entries.clear();
    }

    fn live_ids(&self) -> Vec<String> {
        self.entries.keys().cloned().collect()
    }
}

fn send_session_error(
    tx: &mpsc::Sender<Result<SessionServerEvent, Status>>,
    code: &str,
    message: String,
) {
    let _ = tx.try_send(Ok(SessionServerEvent {
        sequence: 1,
        event: Some(session_server_event::Event::Error(crate::proto::SessionError {
            code: code.to_owned(),
            message,
        })),
    }));
}

#[tokio::test]
async fn worker_eagerly_deletes_intermediate_continuations_across_many_rounds_and_shell_appends() {
    struct State {
        store: BoundedMockStore,
        worker_round: usize,
        worker_exact_flags: Vec<bool>,
        worker_empty_delta_after_append: usize,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.get(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.delete(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(DeleteContinuationResponse { deleted: true, ..Default::default() }))
        }

        async fn append(
            &self,
            req: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            let mut stream = req.into_inner();
            let mut parent_id = String::new();
            while let Some(Ok(item)) = stream.next().await {
                if let Some(append_request::Payload::Header(h)) = item.payload {
                    parent_id = h.parent_continuation_id;
                }
            }
            let mut st = self.0.lock().unwrap();
            if !parent_id.is_empty() && !st.store.get(&parent_id) {
                return Err(Status::not_found(format!(
                    "parent continuation {parent_id:?} not found"
                )));
            }
            let id = st.store.put("app");
            Ok(Response::new(AppendResponse {
                continuation: Some(cont_info(&id, &parent_id, 130)),
                prompt_tokens: 130,
                reused_tokens: 120,
                elapsed_ms: 1,
            }))
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    let tools = allowed_tools(&start);
                    let delta = extract_delta_text(&start);
                    let parent = start.parent_continuation_id.clone();

                    let mut st = state.lock().unwrap();
                    if !st.store.get(&parent) {
                        send_session_error(
                            &tx,
                            "not_found",
                            format!("parent continuation {parent:?} not found"),
                        );
                        continue;
                    }

                    if tools.contains(&"scout") {
                        if delta.contains("Summary:") {
                            let id = st.store.put("trunk-final");
                            drop(st);
                            send_text_turn(&tx, &id, "Deep exploration succeeded.", 220);
                        } else {
                            let id = st.store.put("trunk-call");
                            drop(st);
                            send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "exp-deep",
                                    "scout",
                                    json!({"question": "Run 15 mixed read/shell rounds"}).to_string(),
                                )],
                                150,
                            );
                        }
                    } else {
                        // Explore worker: 15 rounds alternating read and single-shell Append.
                        st.worker_exact_flags.push(start.require_exact_prefix);
                        if start.delta_messages.is_empty() {
                            st.worker_empty_delta_after_append += 1;
                        }
                        let round = st.worker_round;
                        st.worker_round += 1;
                        let id = st.store.put("worker");
                        drop(st);
                        if round < 14 {
                            if round.is_multiple_of(2) {
                                let start = (round / 2) * 20 + 1;
                                let end = start + 19;
                                send_tool_call_turn(
                                    &tx,
                                    &id,
                                    vec![(
                                        0,
                                        &format!("r-{round}"),
                                        "read",
                                        json!({"path": "many.txt", "start_line": start, "end_line": end}).to_string(),
                                    )],
                                    160 + round as u64,
                                );
                            } else {
                                send_tool_call_turn(
                                    &tx,
                                    &id,
                                    vec![(
                                        0,
                                        &format!("sh-{round}"),
                                        "shell",
                                        json!({"command": format!("echo ok-{round}"), "cwd": ".", "timeout_seconds": null}).to_string(),
                                    )],
                                    160 + round as u64,
                                );
                            }
                        } else {
                            send_finish_turn(
                                &tx,
                                &id,
                                json!({
                                    "success": true,
                                    "summary": "Completed 15 worker rounds with eager cleanup.",
                                    "pins": [{"path": "lib.rs", "start_line": 1, "end_line": 3, "note": "alpha"}]
                                }),
                                180,
                            );
                        }
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());
    let many_lines: String = (1..=200).map(|i| format!("line-{i}\n")).collect();
    fs::write(repo.path().join("many.txt"), many_lines).unwrap();

    // Tight 5-entry LRU cap: without eager deletion, 15 rounds + 7 Appends = 22 worker
    // continuations would evict both `root-1` and `trunk-call` mid-turn!
    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(5),
        worker_round: 0,
        worker_exact_flags: Vec::new(),
        worker_empty_delta_after_append: 0,
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    let mut events = Vec::new();
    let res = session
        .run_turn(
            "Run deep explore",
            AnswerFormat::None,
            cancel_rx,
            |ev| events.push(ev),
            &AutoAllowApproval,
        )
        .await
        .unwrap();

    assert_eq!(res.text, "Deep exploration succeeded.");
    assert!(!res.tool_cards[0].is_error);
    let worker_turn_events = events
        .iter()
        .filter(|e| matches!(e, AgentEvent::WorkerTurnCompleted { .. }))
        .count();
    assert_eq!(worker_turn_events, 15);

    let st = state.lock().unwrap();
    assert!(
        st.store.evicted_ids.is_empty(),
        "zero LRU evictions should occur with eager deletion, evicted={:?}",
        st.store.evicted_ids
    );
    assert!(
        st.store.peak_live <= 4,
        "peak live continuations must stay O(1) across 22 worker continuations, got {}",
        st.store.peak_live
    );
    assert_eq!(st.worker_exact_flags.len(), 15);
    assert!(
        st.worker_exact_flags.iter().all(|&req| req),
        "every worker round including post-Append turns must enforce require_exact_prefix"
    );
    assert_eq!(st.worker_empty_delta_after_append, 7);
    let live = st.store.live_ids();
    assert_eq!(
        live.len(),
        2,
        "only root pre-turn checkpoint and final trunk continuation should remain live: {live:?}"
    );

    server_task.abort();
}

#[tokio::test]
async fn cancelled_turn_cleans_up_ephemeral_continuations_and_preserves_next_turn_and_fork() {
    struct State {
        store: BoundedMockStore,
        cancel_turn_round: usize,
        saw_post_cancel_fork_exact: bool,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.get(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.delete(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(DeleteContinuationResponse { deleted: true, ..Default::default() }))
        }

        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unreachable!()
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    let tools = allowed_tools(&start);
                    let delta = extract_delta_text(&start);
                    let parent = start.parent_continuation_id.clone();

                    let should_stall = {
                        let mut st = state.lock().unwrap();
                        if !st.store.get(&parent) {
                            send_session_error(
                                &tx,
                                "not_found",
                                format!("parent continuation {parent:?} not found"),
                            );
                            continue;
                        }

                        if tools.contains(&"scout") {
                            if delta.contains("cancel me") {
                                st.cancel_turn_round = 1;
                                let id = st.store.put("ephemeral-r1");
                                send_tool_call_turn(
                                    &tx,
                                    &id,
                                    vec![(
                                        0,
                                        "exp-c1",
                                        "scout",
                                        json!({"question": "Quick read before cancel"}).to_string(),
                                    )],
                                    120,
                                );
                                false
                            } else if delta.contains("Quick read summary") {
                                // Round 2 of the cancelled turn: stall until client sends CancelTurn.
                                st.cancel_turn_round = 2;
                                let _ = tx.try_send(Ok(SessionServerEvent {
                                    sequence: 1,
                                    event: Some(session_server_event::Event::Started(
                                        TurnStarted {
                                            turn_id: "stall-r2".into(),
                                            prompt_tokens: 150,
                                            reused_tokens: 120,
                                            speculative_grammar_active: true,
                                            parent_prefix_tokens: 120,
                                        },
                                    )),
                                }));
                                true
                            } else if delta.contains("think of a number") {
                                let id = st.store.put("num-trunk");
                                send_tool_call_turn(
                                    &tx,
                                    &id,
                                    vec![(
                                        0,
                                        "exp-num",
                                        "scout",
                                        json!({"question": "Return the number"}).to_string(),
                                    )],
                                    120,
                                );
                                false
                            } else {
                                let id = st.store.put("num-final");
                                send_text_turn(&tx, &id, "The fork returned 42791.", 160);
                                false
                            }
                        } else {
                            let id = st.store.put("w");
                            if active_fork_call_id(&start).as_deref() == Some("exp-num") {
                                st.saw_post_cancel_fork_exact = start.require_exact_prefix;
                                send_finish_turn(
                                    &tx,
                                    &id,
                                    json!({"success": true, "summary": "42791", "pins": []}),
                                    140,
                                );
                            } else {
                                send_finish_turn(
                                    &tx,
                                    &id,
                                    json!({"success": true, "summary": "Quick read summary", "pins": []}),
                                    140,
                                );
                            }
                            false
                        }
                    };
                    if should_stall {
                        tokio::time::sleep(Duration::from_secs(5)).await;
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(16),
        cancel_turn_round: 0,
        saw_post_cancel_fork_exact: false,
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let root_cont = session.continuation_id().to_owned();

    // 1. Run Turn 1 and cancel as soon as Round 2 starts (after Round 1 explore finished).
    let (cancel_tx, cancel_rx) = watch::channel(false);
    let cancel_trigger = cancel_tx.clone();
    let cancelled_turn = session
        .run_turn(
            "please cancel me",
            AnswerFormat::None,
            cancel_rx,
            move |ev| {
                if let AgentEvent::TurnStarted { turn_id, .. } = ev
                    && turn_id == "stall-r2"
                {
                    let _ = cancel_trigger.send(true);
                }
            },
            &AutoAllowApproval,
        )
        .await
        .unwrap();
    assert!(cancelled_turn.cancelled);
    assert_eq!(session.continuation_id(), root_cont);
    assert!(
        session.checkpoints().is_empty(),
        "read-only cancelled turn must pop its uncommitted checkpoint"
    );
    {
        let st = state.lock().unwrap();
        assert_eq!(
            st.store.live_ids(),
            vec![root_cont.clone()],
            "ephemeral trunk and worker continuations from cancelled turn must be deleted"
        );
    }

    // 2. Immediately run Turn 2 off the preserved root continuation and fork `explore`.
    let (_cancel_tx2, cancel_rx2) = watch::channel(false);
    let follow_up = session
        .run_turn(
            "do this test: think of a number and explore",
            AnswerFormat::None,
            cancel_rx2,
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .unwrap();
    assert!(!follow_up.cancelled);
    assert_eq!(follow_up.text, "The fork returned 42791.");
    assert!(state.lock().unwrap().saw_post_cancel_fork_exact);

    server_task.abort();
}

#[tokio::test]
async fn evicted_trunk_continuation_recovers_automatically_on_next_turn_and_probe() {
    struct State {
        store: BoundedMockStore,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.get(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.delete(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(DeleteContinuationResponse { deleted: true, ..Default::default() }))
        }

        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unreachable!()
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    let tools = allowed_tools(&start);
                    let delta = extract_delta_text(&start);
                    let parent = start.parent_continuation_id.clone();

                    let mut st = state.lock().unwrap();
                    if !st.store.get(&parent) {
                        send_session_error(
                            &tx,
                            "not_found",
                            format!("parent continuation {parent:?} not found"),
                        );
                        continue;
                    }

                    if tools.contains(&"scout") {
                        if delta.contains("Turn 1") {
                            let id = st.store.put("t1-call");
                            drop(st);
                            send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "exp-1",
                                    "scout",
                                    json!({"question": "Check alpha"}).to_string(),
                                )],
                                120,
                            );
                        } else if delta.contains("alpha returns 1") {
                            let id = st.store.put("t1-final");
                            drop(st);
                            send_text_turn(&tx, &id, "Turn 1 complete.", 150);
                        } else {
                            let id = st.store.put("t2-final");
                            drop(st);
                            send_text_turn(&tx, &id, "Recovered seamlessly after eviction.", 180);
                        }
                    } else {
                        let id = st.store.put("w");
                        drop(st);
                        send_finish_turn(
                            &tx,
                            &id,
                            json!({
                                "success": true,
                                "summary": "alpha returns 1",
                                "pins": [{"path": "lib.rs", "start_line": 1, "end_line": 3, "note": "alpha"}]
                            }),
                            140,
                        );
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(16),
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    // Turn 1 populates transcript_fallback with user, assistant(tool_call), tool, assistant.
    let t1 = session
        .run_turn(
            "Turn 1",
            AnswerFormat::None,
            cancel_rx.clone(),
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .unwrap();
    assert_eq!(t1.text, "Turn 1 complete.");

    // Simulate server restart / LRU eviction wiping every continuation on the server.
    state.lock().unwrap().store.wipe_all();

    let mut t2_events = Vec::new();
    let t2 = session
        .run_turn(
            "Turn 2 after server restart",
            AnswerFormat::None,
            cancel_rx.clone(),
            |ev| t2_events.push(ev),
            &AutoAllowApproval,
        )
        .await
        .unwrap();
    assert_eq!(t2.text, "Recovered seamlessly after eviction.");
    assert!(
        t2_events.iter().any(|e| matches!(
            e,
            AgentEvent::Warning { message } if message.contains("was missing; rebuilt")
        )),
        "not_found recovery must emit a visible warning"
    );

    // Verify rebuilt CreateContinuation preserved all 9 tools plus the assistant ToolCall chain.
    {
        let st = state.lock().unwrap();
        assert_eq!(st.store.created_requests.len(), 2);
        let rebuilt_req = &st.store.created_requests[1];
        assert!(rebuilt_req.prefill);
        assert_eq!(rebuilt_req.tools.len(), 9);
        assert!(
            rebuilt_req.messages.iter().any(|m| {
                m.parts
                    .iter()
                    .any(|p| matches!(p.part, Some(message_part::Part::ToolCall(_))))
            }),
            "rebuilt continuation must preserve assistant ToolCall parts"
        );
    }

    // Wipe again and verify `/probe` also recovers cleanly from NotFound.
    state.lock().unwrap().store.wipe_all();
    let mut probe_events = Vec::new();
    let probe = session
        .run_probe_with_events(
            "Check alpha again",
            cancel_rx,
            |ev| probe_events.push(ev),
            &AutoAllowApproval,
        )
        .await
        .unwrap();
    assert!(probe.success);
    assert_eq!(probe.pins.len(), 1);
    assert!(probe_events.iter().any(|e| matches!(
        e,
        AgentEvent::Warning { message } if message.contains("was missing; rebuilt")
    )));

    server_task.abort();
}

#[tokio::test]
async fn cancelled_turn_after_modify_keeps_rewind_checkpoint_and_rewinds_files() {
    struct State {
        store: BoundedMockStore,
        worker_step: usize,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.get(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.delete(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(DeleteContinuationResponse { deleted: true, ..Default::default() }))
        }

        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unreachable!()
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    let tools = allowed_tools(&start);
                    let delta = extract_delta_text(&start);
                    let parent = start.parent_continuation_id.clone();

                    let should_stall = {
                        let mut st = state.lock().unwrap();
                        if !st.store.get(&parent) {
                            send_session_error(
                                &tx,
                                "not_found",
                                format!("parent continuation {parent:?} not found"),
                            );
                            continue;
                        }

                        if tools.contains(&"modify") {
                            if delta.contains("Updated alpha") {
                                let _ = tx.try_send(Ok(SessionServerEvent {
                                    sequence: 1,
                                    event: Some(session_server_event::Event::Started(
                                        TurnStarted {
                                            turn_id: "cancel-after-modify".into(),
                                            prompt_tokens: 160,
                                            reused_tokens: 130,
                                            speculative_grammar_active: true,
                                            parent_prefix_tokens: 130,
                                        },
                                    )),
                                }));
                                true
                            } else {
                                let id = st.store.put("ephemeral-mod");
                                send_tool_call_turn(
                                    &tx,
                                    &id,
                                    vec![(
                                        0,
                                        "mod-1",
                                        "modify",
                                        json!({"task": "Change alpha to return 99"}).to_string(),
                                    )],
                                    120,
                                );
                                false
                            }
                        } else {
                            let step = st.worker_step;
                            st.worker_step += 1;
                            let id = st.store.put("w");
                            if step == 0 {
                                send_tool_call_turn(
                                    &tx,
                                    &id,
                                    vec![(
                                        0,
                                        "ed-1",
                                        "edit",
                                        json!({
                                            "path": "lib.rs",
                                            "target": "pub fn alpha() -> i32 {\n    1\n}",
                                            "replacement": "pub fn alpha() -> i32 {\n    99\n}"
                                        })
                                        .to_string(),
                                    )],
                                    130,
                                );
                            } else {
                                send_finish_turn(
                                    &tx,
                                    &id,
                                    json!({"success": true, "summary": "Updated alpha to 99", "pins": []}),
                                    140,
                                );
                            }
                            false
                        }
                    };
                    if should_stall {
                        tokio::time::sleep(Duration::from_secs(5)).await;
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());
    let original_lib = fs::read_to_string(repo.path().join("lib.rs")).unwrap();

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(16),
        worker_step: 0,
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));

    let (cancel_tx, cancel_rx) = watch::channel(false);
    let cancel_trigger = cancel_tx.clone();
    let res = session
        .run_turn(
            "Modify alpha then cancel",
            AnswerFormat::None,
            cancel_rx,
            move |ev| {
                if let AgentEvent::TurnStarted { turn_id, .. } = ev
                    && turn_id == "cancel-after-modify"
                {
                    let _ = cancel_trigger.send(true);
                }
            },
            &AutoAllowApproval,
        )
        .await
        .unwrap();
    assert!(res.cancelled);
    assert!(
        fs::read_to_string(repo.path().join("lib.rs"))
            .unwrap()
            .contains("99")
    );
    assert_eq!(
        session.checkpoints().len(),
        1,
        "cancelled turn that already wrote repo edits must retain its pre-turn checkpoint for /rewind"
    );

    session.rewind(None).await.unwrap();
    assert_eq!(
        fs::read_to_string(repo.path().join("lib.rs")).unwrap(),
        original_lib
    );

    server_task.abort();
}

#[tokio::test]
async fn multi_round_trunk_eagerly_deletes_superseded_trunk_continuations() {
    struct State {
        store: BoundedMockStore,
        trunk_round: usize,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.get(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.delete(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(DeleteContinuationResponse { deleted: true, ..Default::default() }))
        }

        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unreachable!()
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    let tools = allowed_tools(&start);
                    let parent = start.parent_continuation_id.clone();

                    let mut st = state.lock().unwrap();
                    if !st.store.get(&parent) {
                        send_session_error(
                            &tx,
                            "not_found",
                            format!("parent continuation {parent:?} not found"),
                        );
                        continue;
                    }

                    if tools.contains(&"scout") {
                        let round = st.trunk_round;
                        st.trunk_round += 1;
                        let id = st.store.put(&format!("trunk-r{round}"));
                        drop(st);
                        if round < 4 {
                            send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    &format!("exp-r{round}"),
                                    "scout",
                                    json!({"question": format!("Round {round}")}).to_string(),
                                )],
                                120 + round as u64 * 10,
                            );
                        } else {
                            send_text_turn(&tx, &id, "All 4 rounds complete.", 180);
                        }
                    } else {
                        let id = st.store.put("w");
                        drop(st);
                        send_finish_turn(
                            &tx,
                            &id,
                            json!({"success": true, "summary": "round ok", "pins": []}),
                            150,
                        );
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    // Tight 4-entry LRU cap across 4 trunk rounds + 4 explore forks (9 continuations total).
    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(4),
        trunk_round: 0,
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    let res = session
        .run_turn(
            "Run 4 trunk rounds",
            AnswerFormat::None,
            cancel_rx,
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .unwrap();
    assert_eq!(res.text, "All 4 rounds complete.");
    assert_eq!(res.tool_rounds, 4);

    let st = state.lock().unwrap();
    assert!(
        st.store.evicted_ids.is_empty(),
        "zero LRU evictions should occur across multi-round trunk turns, evicted={:?}",
        st.store.evicted_ids
    );
    assert!(
        st.store.peak_live <= 3,
        "peak live continuations must stay <= 3, got {}",
        st.store.peak_live
    );
    let live = st.store.live_ids();
    assert_eq!(
        live.len(),
        2,
        "only pre-turn root and final trunk continuation should remain live: {live:?}"
    );

    server_task.abort();
}

#[test]
fn fork_activation_deltas_unambiguously_identify_active_call_without_relying_on_call_ids() {
    let calls = vec![
        make_tool_call_part("c1", "modify", r#"{"task":"FEATURE A: indexes"}"#),
        make_tool_call_part("c2", "modify", r#"{"task":"FEATURE B: transactions"}"#),
        make_tool_call_part("c3", "modify", r#"{"task":"FEATURE C: CLI binary"}"#),
    ];
    let deltas = build_fork_activation_deltas(
        &calls,
        "c2",
        "FEATURE B: transactions",
        "ACTIVE EDIT TRANSACTION",
        "[MODIFY — AUTONOMOUS BUILDER]\nFEATURE B: transactions",
    );
    assert_eq!(deltas.len(), 4);
    let texts: Vec<String> = deltas[..3]
        .iter()
        .map(|m| match &m.parts[0].part {
            Some(message_part::Part::ToolResult(tr)) => tr.content.clone(),
            other => panic!("expected ToolResult, got {other:?}"),
        })
        .collect();
    assert!(texts[0].contains("PARALLEL SIBLING"));
    assert!(texts[0].contains("call 1 of 3"));
    assert!(texts[0].contains("call 2 of 3"));
    assert!(texts[0].contains("FEATURE B: transactions"));

    assert!(texts[1].contains("ACTIVE EDIT TRANSACTION"));
    assert!(texts[1].contains("ACTIVE CALL 2 OF 3"));
    assert!(texts[1].contains("FEATURE B: transactions"));
    assert!(!texts[1].contains("FEATURE C"));

    assert!(texts[2].contains("PARALLEL SIBLING"));
    assert!(texts[2].contains("call 3 of 3"));
    assert!(texts[2].contains("call 2 of 3"));
    assert!(texts[2].contains("FEATURE B: transactions"));

    assert_eq!(deltas[3].role, Role::User as i32);
    match &deltas[3].parts[0].part {
        Some(message_part::Part::Text(t)) => assert!(t.contains("FEATURE B: transactions")),
        other => panic!("expected trailing User Text directive, got {other:?}"),
    }

    // Single-call activation must emit a concise Tool status plus a trailing User prompt.
    let single = vec![make_tool_call_part(
        "only",
        "scout",
        r#"{"question":"Check Cargo.toml dependencies"}"#,
    )];
    let single_deltas = build_fork_activation_deltas(
        &single,
        "only",
        "Check Cargo.toml dependencies",
        "ACTIVE READ-ONLY TRANSACTION",
        "[SCOUT — SUB-MISSION]\nCheck Cargo.toml dependencies",
    );
    assert_eq!(single_deltas.len(), 2);
    let single_text = match &single_deltas[0].parts[0].part {
        Some(message_part::Part::ToolResult(tr)) => tr.content.clone(),
        other => panic!("expected ToolResult, got {other:?}"),
    };
    assert!(single_text.contains("ACTIVE READ-ONLY TRANSACTION"));
    assert!(single_text.contains("ACTIVE TRANSACTION SCOPE: Check Cargo.toml dependencies"));
    assert_eq!(single_deltas[1].role, Role::User as i32);
    match &single_deltas[1].parts[0].part {
        Some(message_part::Part::Text(t)) => {
            assert!(t.contains("[SCOUT — SUB-MISSION]"));
            assert!(t.contains("Check Cargo.toml dependencies"));
        }
        other => panic!("expected trailing User Text directive, got {other:?}"),
    }
}

#[tokio::test]
async fn loop_guard_on_strict_tools_avoids_continue_final_message_on_trunk_and_worker() {
    struct State {
        store: BoundedMockStore,
        trunk_attempts: usize,
        worker_attempts: usize,
        saw_continue_final_message: Vec<String>,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-strict-qwen".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                tool_parser_kind: "qwen_coder".into(),
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.get(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.delete(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(DeleteContinuationResponse { deleted: true, ..Default::default() }))
        }

        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unreachable!()
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    let tools = allowed_tools(&start);
                    let delta = extract_delta_text(&start);
                    let parent = start.parent_continuation_id.clone();

                    let should_stall = {
                        let mut st = state.lock().unwrap();
                        if !st.store.get(&parent) {
                            send_session_error(
                                &tx,
                                "not_found",
                                format!("parent continuation {parent:?} not found"),
                            );
                            continue;
                        }
                        st.saw_continue_final_message
                            .push(start.continue_final_message.clone());
                        // Reject continue_final_message with strict_tools, matching real Helios.
                        if !start.continue_final_message.is_empty() {
                            send_session_error(
                                &tx,
                                "internal",
                                "structured output cannot continue an existing assistant message"
                                    .into(),
                            );
                            continue;
                        }

                        let emit_loop = |tx: &mpsc::Sender<Result<SessionServerEvent, Status>>| {
                            let _ = tx.try_send(Ok(SessionServerEvent {
                                sequence: 1,
                                event: Some(session_server_event::Event::Started(TurnStarted {
                                    turn_id: "loop-strict".into(),
                                    prompt_tokens: 150,
                                    reused_tokens: 100,
                                    speculative_grammar_active: true,
                                    parent_prefix_tokens: 100,
                                })),
                            }));
                            let clean = "I inspected the parser carefully and verified the AST enum before looping. ";
                            let _ = tx.try_send(Ok(SessionServerEvent {
                                sequence: 2,
                                event: Some(session_server_event::Event::ReasoningDelta(
                                    ReasoningDelta {
                                        text: clean.into(),
                                    },
                                )),
                            }));
                            let rep = "Wait let me double check the exact same SQL token rule again!! ";
                            for i in 0..5u64 {
                                let _ = tx.try_send(Ok(SessionServerEvent {
                                    sequence: 3 + i,
                                    event: Some(session_server_event::Event::ReasoningDelta(
                                        ReasoningDelta { text: rep.into() },
                                    )),
                                }));
                            }
                        };

                        if tools.contains(&"scout") {
                            let attempt = st.trunk_attempts;
                            st.trunk_attempts += 1;
                            if attempt == 0 {
                                emit_loop(&tx);
                                true
                            } else if attempt == 1 {
                                assert!(
                                    delta.contains("repetition loop"),
                                    "strict-tools loop recovery must use a User nudge: {delta:?}"
                                );
                                let id = st.store.put("trunk-call");
                                send_tool_call_turn(
                                    &tx,
                                    &id,
                                    vec![(
                                        0,
                                        "exp-strict",
                                        "scout",
                                        json!({"question": "Trigger worker loop too"}).to_string(),
                                    )],
                                    160,
                                );
                                false
                            } else {
                                let id = st.store.put("trunk-final");
                                send_text_turn(&tx, &id, "Both trunk and worker recovered cleanly.", 200);
                                false
                            }
                        } else {
                            let attempt = st.worker_attempts;
                            st.worker_attempts += 1;
                            if attempt == 0 {
                                emit_loop(&tx);
                                true
                            } else {
                                assert!(
                                    delta.contains("repetition loop"),
                                    "strict-tools worker loop recovery must use a User nudge: {delta:?}"
                                );
                                let id = st.store.put("w-recovered");
                                send_finish_turn(
                                    &tx,
                                    &id,
                                    json!({"success": true, "summary": "worker recovered", "pins": []}),
                                    180,
                                );
                                false
                            }
                        }
                    };
                    if should_stall {
                        tokio::time::sleep(Duration::from_secs(2)).await;
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(16),
        trunk_attempts: 0,
        worker_attempts: 0,
        saw_continue_final_message: Vec::new(),
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    let mut events = Vec::new();
    let res = session
        .run_turn(
            "Test strict loop recovery",
            AnswerFormat::None,
            cancel_rx,
            |ev| events.push(ev),
            &AutoAllowApproval,
        )
        .await
        .unwrap();

    assert_eq!(res.text, "Both trunk and worker recovered cleanly.");
    assert!(!res.tool_cards[0].is_error);
    let loop_broken_count = events
        .iter()
        .filter(|e| matches!(e, AgentEvent::LoopBroken { kept_reasoning_chars: 0, .. }))
        .count();
    assert_eq!(
        loop_broken_count, 2,
        "both trunk and worker must emit LoopBroken with kept_reasoning_chars=0 under strict_tools"
    );
    {
        let st = state.lock().unwrap();
        assert!(
            st.saw_continue_final_message.iter().all(String::is_empty),
            "must never send continue_final_message when strict_tools is true: {:?}",
            st.saw_continue_final_message
        );
    }

    server_task.abort();
}

#[tokio::test]
async fn output_schema_instructs_user_delta_and_repeated_identical_tool_calls_break_cleanly() {
    struct State {
        store: BoundedMockStore,
        trunk_starts: Vec<StartTurn>,
        worker_rounds: usize,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-dsml".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                tool_parser_kind: "dsml".into(),
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.get(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.delete(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(DeleteContinuationResponse { deleted: true, ..Default::default() }))
        }

        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unreachable!()
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    let tools = allowed_tools(&start);
                    let delta = extract_delta_text(&start);
                    let parent = start.parent_continuation_id.clone();

                    let mut st = state.lock().unwrap();
                    if !st.store.get(&parent) {
                        send_session_error(
                            &tx,
                            "not_found",
                            format!("parent continuation {parent:?} not found"),
                        );
                        continue;
                    }

                    if tools.contains(&"scout") {
                        st.trunk_starts.push(start.clone());
                        let id = st.store.put("t");
                        drop(st);
                        if delta.contains("Repeated identical tool call detected") {
                            send_text_turn(&tx, &id, r#"{"ok":true}"#, 200);
                        } else {
                            // Repeat the exact same explore call across rounds until nudged.
                            send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "dup-exp",
                                    "scout",
                                    json!({"question": "ez merge"}).to_string(),
                                )],
                                150,
                            );
                        }
                    } else {
                        st.worker_rounds += 1;
                        let id = st.store.put("w");
                        drop(st);
                        // Worker repeats the exact same read call forever; harness must break it
                        // cleanly after 4 consecutive identical rounds without spinning forever.
                        send_tool_call_turn(
                            &tx,
                            &id,
                            vec![(
                                0,
                                "dup-read",
                                "read",
                                json!({"path": "lib.rs", "start_line": 1, "end_line": 2}).to_string(),
                            )],
                            160,
                        );
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(16),
        trunk_starts: Vec::new(),
        worker_rounds: 0,
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    let schema = json!({
        "type": "object",
        "properties": { "ok": { "type": "boolean" } },
        "required": ["ok"],
        "additionalProperties": false
    })
    .to_string();

    let res = session
        .run_turn(
            "Verify and return JSON",
            AnswerFormat::JsonSchema(schema.clone()),
            cancel_rx,
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .unwrap();

    assert_eq!(res.text, r#"{"ok":true}"#);
    assert_eq!(res.tool_rounds, 3);
    assert!(
        res.tool_cards[0]
            .content
            .contains("worker repeated identical tool calls across 4 consecutive rounds")
    );
    assert!(
        res.tool_cards[2]
            .content
            .contains("Repeated identical tool call detected")
    );
    assert!(res.tool_cards[2].content.contains("[OUTPUT FORMAT]"));

    {
        let st = state.lock().unwrap();
        let first_delta = extract_delta_text(&st.trunk_starts[0]);
        assert!(
            first_delta.contains("[OUTPUT FORMAT]") && first_delta.contains(&schema),
            "first user delta must carry the AnswerFormat schema when TOOL_CHOICE_ALLOWED preserves system prefix: {first_delta:?}"
        );
        // First 2 identical trunk rounds each ran the looping worker (4 worker rounds each = 8);
        // the 3rd identical trunk round returned the error nudge directly without spawning a 3rd fork.
        assert_eq!(st.worker_rounds, 8);
    }

    server_task.abort();
}

#[tokio::test]
async fn lark_answer_format_defers_to_tool_free_final_turn_under_strict_tools() {
    struct State {
        store: BoundedMockStore,
        trunk_starts: Vec<StartTurn>,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-dsml".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                tool_parser_kind: "dsml".into(),
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.get(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.delete(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(DeleteContinuationResponse { deleted: true, ..Default::default() }))
        }

        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unreachable!()
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    let tools = allowed_tools(&start);
                    let parent = start.parent_continuation_id.clone();

                    let mut st = state.lock().unwrap();
                    if !st.store.get(&parent) {
                        send_session_error(
                            &tx,
                            "not_found",
                            format!("parent continuation {parent:?} not found"),
                        );
                        continue;
                    }
                    // Reject Lark + active strict tools just like real Helios on tag-delimited models.
                    if !tools.is_empty()
                        && matches!(
                            start.answer_constraint.as_ref().and_then(|c| c.constraint.as_ref()),
                            Some(answer_constraint::Constraint::Lark(_))
                        )
                    {
                        send_session_error(
                            &tx,
                            "invalid_argument",
                            "custom Lark response grammars cannot be combined with strict function tools on tag-delimited models".into(),
                        );
                        continue;
                    }

                    if tools.contains(&"scout") {
                        st.trunk_starts.push(start.clone());
                        let round = st.trunk_starts.len();
                        let id = st.store.put(&format!("t-{round}"));
                        drop(st);
                        if round == 1 {
                            send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "exp-lark",
                                    "scout",
                                    json!({"question": "Count tests"}).to_string(),
                                )],
                                120,
                            );
                        } else {
                            send_text_turn(&tx, &id, "Found 64 passing tests.", 160);
                        }
                    } else if tools.is_empty() {
                        st.trunk_starts.push(start.clone());
                        let id = st.store.put("t-lark");
                        drop(st);
                        send_text_turn(&tx, &id, "TESTS=64 STATUS=PASS", 190);
                    } else {
                        let id = st.store.put("w");
                        drop(st);
                        send_finish_turn(
                            &tx,
                            &id,
                            json!({"success": true, "summary": "64 passed", "pins": []}),
                            140,
                        );
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(16),
        trunk_starts: Vec::new(),
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    let lark = "start: \"TESTS=\" /[0-9]+/ \" STATUS=\" (\"PASS\" | \"FAIL\")".to_owned();

    let res = session
        .run_turn(
            "Count tests and report status",
            AnswerFormat::Lark(lark.clone()),
            cancel_rx,
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .unwrap();

    assert_eq!(res.text, "TESTS=64 STATUS=PASS");
    let st = state.lock().unwrap();
    assert_eq!(st.trunk_starts.len(), 3);
    assert!(st.trunk_starts[0].answer_constraint.is_none());
    assert!(st.trunk_starts[1].answer_constraint.is_none());
    assert!(matches!(
        st.trunk_starts[2]
            .answer_constraint
            .as_ref()
            .and_then(|c| c.constraint.as_ref()),
        Some(answer_constraint::Constraint::Lark(src)) if src == &lark
    ));
    assert!(allowed_tools(&st.trunk_starts[2]).is_empty());
    assert_eq!(
        st.store.live_ids().len(),
        2,
        "intermediate pre-Lark trunk continuations must be eagerly deleted"
    );

    server_task.abort();
}

#[tokio::test]
async fn worker_blocks_redundant_rereads_and_jittered_read_cycles_while_allowing_post_edit_rereads() {
    struct State {
        store: BoundedMockStore,
        explore_round: usize,
        modify_round: usize,
        explore_tool_results: Vec<(bool, String)>,
        modify_tool_results: Vec<(bool, String)>,
    }

    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _req: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-dsml".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                tool_parser_kind: "dsml".into(),
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            _req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = self.0.lock().unwrap().store.put("root");
            Ok(Response::new(cont_info(&id, "", 80)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            if !self.0.lock().unwrap().store.get(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(cont_info(&id, "", 80)))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let deleted = self
                .0
                .lock()
                .unwrap()
                .store
                .delete(&req.into_inner().continuation_id);
            Ok(Response::new(DeleteContinuationResponse { deleted, ..Default::default() }))
        }

        async fn append(
            &self,
            _req: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        type SessionStream = Pin<Box<dyn Stream<Item = Result<SessionServerEvent, Status>> + Send>>;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(64);
            tokio::spawn(async move {
                while let Some(Ok(ev)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = ev.event else {
                        continue;
                    };
                    let tools = allowed_tools(&start);
                    let is_trunk = tools.contains(&"scout");
                    let is_modify = tools.contains(&"edit");
                    let mut st = state.lock().unwrap();
                    if is_trunk {
                        let id = st.store.put("trunk");
                        let has_explore_res = start.delta_messages.iter().any(|m| {
                            m.parts.iter().any(|p| {
                                matches!(
                                    &p.part,
                                    Some(message_part::Part::ToolResult(tr)) if tr.name == "scout"
                                )
                            })
                        });
                        let has_modify_res = start.delta_messages.iter().any(|m| {
                            m.parts.iter().any(|p| {
                                matches!(
                                    &p.part,
                                    Some(message_part::Part::ToolResult(tr)) if tr.name == "modify"
                                )
                            })
                        });
                        drop(st);
                        if has_modify_res {
                            send_text_turn(&tx, &id, "Done.", 180);
                        } else if has_explore_res {
                            send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "mod-1",
                                    "modify",
                                    json!({"task": "Update lib.rs and re-read it"}).to_string(),
                                )],
                                150,
                            );
                        } else {
                            send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "exp-1",
                                    "scout",
                                    json!({"question": "Inspect lib.rs"}).to_string(),
                                )],
                                120,
                            );
                        }
                    } else if !is_modify {
                        for m in &start.delta_messages {
                            for p in &m.parts {
                                if let Some(message_part::Part::ToolResult(tr)) = &p.part
                                    && tr.name == "read"
                                {
                                    st.explore_tool_results
                                        .push((tr.is_error, tr.content.clone()));
                                }
                            }
                        }
                        let r = st.explore_round;
                        st.explore_round += 1;
                        let id = st.store.put("exp-w");
                        drop(st);
                        let (s, e) = match r {
                            0 => (1, 50),
                            1 => (10, 10),
                            2 => (10, 12),
                            3 => (10, 10),
                            _ => (10, 11),
                        };
                        send_tool_call_turn(
                            &tx,
                            &id,
                            vec![(
                                0,
                                &format!("rd-{r}"),
                                "read",
                                json!({"path": "src/big.rs", "start_line": s, "end_line": e})
                                    .to_string(),
                            )],
                            140 + r as u64,
                        );
                    } else {
                        for m in &start.delta_messages {
                            for p in &m.parts {
                                if let Some(message_part::Part::ToolResult(tr)) = &p.part
                                    && tr.name == "read"
                                {
                                    st.modify_tool_results
                                        .push((tr.is_error, tr.content.clone()));
                                }
                            }
                        }
                        let r = st.modify_round;
                        st.modify_round += 1;
                        let id = st.store.put("mod-w");
                        drop(st);
                        match r {
                            0 => send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "mr-0",
                                    "read",
                                    json!({"path": "src/big.rs", "start_line": 1, "end_line": 50})
                                        .to_string(),
                                )],
                                160,
                            ),
                            1 => send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "me-1",
                                    "edit",
                                    json!({"path": "src/big.rs", "target": "line 10", "replacement": "line 10 updated"})
                                        .to_string(),
                                )],
                                170,
                            ),
                            2 => send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "mr-2",
                                    "read",
                                    json!({"path": "src/big.rs", "start_line": 1, "end_line": 50})
                                        .to_string(),
                                )],
                                180,
                            ),
                            _ => send_finish_turn(
                                &tx,
                                &id,
                                json!({"success": true, "summary": "Edited and verified.", "pins": []}),
                                190,
                            ),
                        }
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());
    fs::create_dir_all(repo.path().join("src")).unwrap();
    let big_src: String = (1..=60).map(|i| format!("// line {i}\n")).collect();
    fs::write(repo.path().join("src/big.rs"), big_src).unwrap();

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(64),
        explore_round: 0,
        modify_round: 0,
        explore_tool_results: Vec::new(),
        modify_tool_results: Vec::new(),
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    let res = session
        .run_turn(
            "Check then edit src/big.rs",
            AnswerFormat::None,
            cancel_rx,
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .unwrap();

    assert_eq!(res.text, "Done.");
    assert!(
        res.tool_cards[0]
            .content
            .contains("worker repeatedly re-read unchanged file ranges"),
        "expected redundant-read termination, got: {}",
        res.tool_cards[0].content
    );
    assert!(!res.tool_cards[1].is_error, "modify worker must succeed");

    let st = state.lock().unwrap();
    assert_eq!(st.explore_round, 5, "jittered redundant read loop must terminate on 4th strike");
    assert_eq!(st.explore_tool_results.len(), 4);
    assert!(!st.explore_tool_results[0].0, "initial read succeeds");
    assert!(st.explore_tool_results[1].0 && st.explore_tool_results[1].1.contains("Redundant read"));
    assert!(st.explore_tool_results[2].0 && st.explore_tool_results[2].1.contains("Redundant read"));
    assert!(st.explore_tool_results[3].0 && st.explore_tool_results[3].1.contains("Redundant read"));

    assert_eq!(st.modify_tool_results.len(), 2);
    assert!(!st.modify_tool_results[0].0, "initial modify read succeeds");
    assert!(
        !st.modify_tool_results[1].0 && st.modify_tool_results[1].1.contains("line 10 updated"),
        "post-edit re-read must succeed after workspace mutation"
    );

    server_task.abort();
}

#[tokio::test]
async fn explore_guard_blocks_readonly_writes_and_consecutive_noop_shells_with_explicit_redirect() {
    struct State {
        store: BoundedMockStore,
        trunk_round: usize,
        explore_one_round: usize,
        explore_two_round: usize,
        explore_one_deltas: Vec<(bool, String)>,
        explore_two_deltas: Vec<(bool, String)>,
        appended_texts: Vec<String>,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 32_768,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            _: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = self.0.lock().unwrap().store.put("root");
            Ok(Response::new(cont_info(&id, "", 80)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            if self.0.lock().unwrap().store.get(&id) {
                Ok(Response::new(cont_info(&id, "", 80)))
            } else {
                Err(Status::not_found(format!("continuation {id} not found")))
            }
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let deleted = self
                .0
                .lock()
                .unwrap()
                .store
                .delete(&req.into_inner().continuation_id);
            Ok(Response::new(DeleteContinuationResponse { deleted, ..Default::default() }))
        }

        async fn append(
            &self,
            req: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            let mut s = req.into_inner();
            let mut parent = String::new();
            let mut appended = String::new();
            while let Some(Ok(item)) = s.next().await {
                match item.payload {
                    Some(append_request::Payload::Header(h)) => {
                        parent = h.parent_continuation_id;
                    }
                    Some(append_request::Payload::Chunk(c)) => {
                        appended.push_str(&c.text);
                    }
                    None => {}
                }
            }
            let mut st = self.0.lock().unwrap();
            st.appended_texts.push(appended);
            let id = st.store.put("append");
            Ok(Response::new(AppendResponse {
                continuation: Some(cont_info(&id, &parent, 120)),
                prompt_tokens: 120,
                reused_tokens: 80,
                elapsed_ms: 1,
            }))
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    let tools = allowed_tools(&start);
                    let mut st = state.lock().unwrap();
                    let parent = start.parent_continuation_id.clone();
                    if !st.store.get(&parent) {
                        send_session_error(&tx, "not_found", format!("missing {parent}"));
                        continue;
                    }

                    if tools.contains(&"scout") {
                        let r = st.trunk_round;
                        st.trunk_round += 1;
                        let id = st.store.put("trunk");
                        drop(st);
                        match r {
                            0 => send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "exp-ro",
                                    "scout",
                                    json!({"question": "Inspect lib.rs only"}).to_string(),
                                )],
                                120,
                            ),
                            1 => send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "exp-noop",
                                    "scout",
                                    json!({"question": "Check directory layout"}).to_string(),
                                )],
                                150,
                            ),
                            _ => send_text_turn(&tx, &id, "Both explore guards verified.", 180),
                        }
                    } else if st.trunk_round == 1 {
                        // First explore: read (sees scope reminder), write attempt (gets EROFS
                        // redirect), then two no-op echo probes (nudged on #1 after EROFS,
                        // terminated on #2).
                        for m in &start.delta_messages {
                            for p in &m.parts {
                                if let Some(message_part::Part::ToolResult(tr)) = &p.part {
                                    st.explore_one_deltas
                                        .push((tr.is_error, tr.content.clone()));
                                }
                            }
                        }
                        let r = st.explore_one_round;
                        st.explore_one_round += 1;
                        let id = st.store.put("exp1");
                        drop(st);
                        match r {
                            0 => send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "r1",
                                    "read",
                                    json!({"path": "lib.rs", "start_line": 1, "end_line": 10})
                                        .to_string(),
                                )],
                                130,
                            ),
                            1 => send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "w1",
                                    "shell",
                                    json!({"command": "touch lib.rs.probe", "cwd": ".", "timeout_seconds": null})
                                        .to_string(),
                                )],
                                135,
                            ),
                            2 => send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "n1",
                                    "shell",
                                    json!({"command": "echo switching to modify", "cwd": ".", "timeout_seconds": null})
                                        .to_string(),
                                )],
                                140,
                            ),
                            _ => send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "n2",
                                    "shell",
                                    json!({"command": "echo still stuck", "cwd": ".", "timeout_seconds": null})
                                        .to_string(),
                                )],
                                145,
                            ),
                        }
                    } else {
                        // Second explore: 1st echo allowed, real `ls` resets counter, then 3
                        // consecutive echoes -> #1 allowed, #2 nudged, #3 terminated.
                        for m in &start.delta_messages {
                            for p in &m.parts {
                                if let Some(message_part::Part::ToolResult(tr)) = &p.part {
                                    st.explore_two_deltas
                                        .push((tr.is_error, tr.content.clone()));
                                }
                            }
                        }
                        let r = st.explore_two_round;
                        st.explore_two_round += 1;
                        let id = st.store.put("exp2");
                        drop(st);
                        let cmd = match r {
                            0 => "echo warmup",
                            1 => "ls -1",
                            2 => "echo probe-1",
                            3 => "echo probe-2",
                            _ => "echo probe-3",
                        };
                        send_tool_call_turn(
                            &tx,
                            &id,
                            vec![(
                                0,
                                &format!("s-{r}"),
                                "shell",
                                json!({"command": cmd, "cwd": ".", "timeout_seconds": null})
                                    .to_string(),
                            )],
                            160 + r as u64,
                        );
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(64),
        trunk_round: 0,
        explore_one_round: 0,
        explore_two_round: 0,
        explore_one_deltas: Vec::new(),
        explore_two_deltas: Vec::new(),
        appended_texts: Vec::new(),
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    let res = session
        .run_turn(
            "Verify explore guards",
            AnswerFormat::None,
            cancel_rx,
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .unwrap();

    assert_eq!(res.text, "Both explore guards verified.");
    assert!(
        res.tool_cards[0]
            .content
            .contains("consecutive no-op shell commands"),
        "expected no-op termination after EROFS, got: {}",
        res.tool_cards[0].content
    );
    assert!(
        res.tool_cards[1]
            .content
            .contains("consecutive no-op shell commands"),
        "expected no-op termination on 3rd consecutive echo, got: {}",
        res.tool_cards[1].content
    );
    assert!(!repo.path().join("lib.rs.probe").exists());

    let st = state.lock().unwrap();
    assert_eq!(st.explore_one_round, 4);
    // Delta 0: activation with scope; Delta 1: read with scope reminder; Delta 2: EROFS redirect;
    // Delta 3: immediate no-op shell nudge after EROFS.
    assert!(st.explore_one_deltas[0].1.contains("ACTIVE TRANSACTION SCOPE: Inspect lib.rs only"));
    assert!(st.explore_one_deltas[1].1.contains("`read`, `grep`, `shell`, `finish`"));
    assert!(st.explore_one_deltas[1].1.contains("Inspect lib.rs only"));
    assert!(
        st.explore_one_deltas[2].0
            && st.explore_one_deltas[2]
                .1
                .contains("[SCOUT — READ-ONLY WRITE BLOCKED]"),
        "expected EROFS redirect, got: {:?}",
        st.explore_one_deltas[2]
    );
    assert!(
        st.explore_one_deltas[3].0
            && st.explore_one_deltas[3]
                .1
                .contains("No-op shell command blocked"),
        "expected immediate no-op nudge after EROFS, got: {:?}",
        st.explore_one_deltas[3]
    );

    assert_eq!(st.explore_two_round, 5);
    // Delta 0 is activation; rounds 0, 1, 2 used Append (no delta); round 3 (2nd consecutive
    // echo after ls reset) produced the no-op nudge delta!
    assert_eq!(st.explore_two_deltas.len(), 2);
    assert!(
        st.explore_two_deltas[1].0
            && st.explore_two_deltas[1]
                .1
                .contains("No-op shell command blocked"),
        "expected no-op nudge on 2nd consecutive echo, got: {:?}",
        st.explore_two_deltas[1]
    );
    assert!(
        st.appended_texts
            .iter()
            .any(|t| t.contains("`read`, `grep`, `shell`, `finish`")
                && t.contains("Check directory layout")),
        "explore Append stream must include the read-only scope trailer: {:?}",
        st.appended_texts
    );

    server_task.abort();
}

fn continuation_message_text(message: &ConversationMessage) -> String {
    let mut text = String::new();
    for part in &message.parts {
        if let Some(message_part::Part::Text(body)) = &part.part {
            text.push_str(body);
        }
    }
    text
}

#[test]
fn main_system_prompt_text_appends_repository_guidance_once_and_stays_byte_identical() {
    let repo = TempDir::new().unwrap();
    init_git_repo(repo.path());
    fs::write(repo.path().join("AGENTS.md"), "Run cargo test offline.\n").unwrap();

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    let capabilities = CapabilitiesResponse::default();
    let default_text = default_main_system_prompt(capabilities.supports_vision);
    let first = AgentSession::main_system_prompt_text(&cfg, &capabilities);
    let second = AgentSession::main_system_prompt_text(&cfg, &capabilities);
    assert_eq!(
        first, second,
        "message 0 must be byte-identical across constructions so forks keep sharing the KV prefix"
    );
    assert!(first.starts_with(&default_text));
    assert!(first.contains("Run cargo test offline."));

    cfg.load_agents_md = false;
    assert_eq!(
        AgentSession::main_system_prompt_text(&cfg, &capabilities),
        default_text
    );
}

#[test]
fn default_main_system_prompt_names_image_tools_only_on_vision_cores() {
    let text = default_main_system_prompt(false);
    let vision = default_main_system_prompt(true);

    assert!(
        !text.contains("view_image") && !text.contains("image_pins"),
        "a text-only core must not be offered image tools: {text}"
    );
    assert!(text.contains(
        "- `scout(question)`: optional, rapid read-only orientation/lookup (`read`, `grep`, `shell`, `finish`)"
    ));
    assert!(text.contains(
        "invariant/defect audit (`read`, `grep`, `shell`, `finish`) over named files, symbols, or stages"
    ));
    assert!(text.contains(
        "- `modify(task)`: autonomous builder in an isolated copy-on-write workspace (`read`, `grep`, `edit`, `write`, `shell`, `finish`)"
    ));

    assert!(vision.contains(
        "- `scout(question)`: optional, rapid read-only orientation/lookup (`read`, `grep`, `view_image`, `shell`, `finish`)"
    ));
    assert!(vision.contains(
        "invariant/defect audit (`read`, `grep`, `view_image`, `shell`, `finish`) over named files"
    ));
    assert!(vision.contains(
        "- `modify(task)`: autonomous builder in an isolated copy-on-write workspace (`read`, `grep`, `view_image`, `edit`, `write`, `shell`, `finish`)"
    ));
    assert!(
        vision.contains("`modify` may finish with `image_pins`"),
        "a vision core states where image pins come from: {vision}"
    );

    // The variants differ only by the three specialist tool lists and the image rule, so the
    // routing and working-agreement text stays byte-identical across cores.
    let image_rule = vision
        .split("failed or cancelled calls roll back atomically.\n")
        .nth(1)
        .and_then(|tail| tail.split("\nWorking agreements with the user:").next())
        .expect("the image rule follows the modify contract");
    assert!(
        image_rule.trim_end().starts_with("- Images:"),
        "unexpected segment between the modify contract and the working agreements: {image_rule:?}"
    );
    let without_images = vision.replace(image_rule, "");
    let text_with_vision_lists = text
        .replace(
            "(`read`, `grep`, `shell`, `finish`) for locating",
            "(`read`, `grep`, `view_image`, `shell`, `finish`) for locating",
        )
        .replace(
            "(`read`, `grep`, `shell`, `finish`) over named",
            "(`read`, `grep`, `view_image`, `shell`, `finish`) over named",
        )
        .replace(
            "(`read`, `grep`, `edit`, `write`, `shell`, `finish`)",
            "(`read`, `grep`, `view_image`, `edit`, `write`, `shell`, `finish`)",
        );
    assert_eq!(
        without_images, text_with_vision_lists,
        "the two variants must differ only by the specialist tool lists and the image rule"
    );
}

#[test]
fn default_main_system_prompt_states_user_working_agreements_and_prose_rules() {
    let text = default_main_system_prompt(false);

    let agreements = text
        .split("Working agreements with the user:\n")
        .nth(1)
        .and_then(|tail| tail.split("\n\nUser-facing prose:\n").next())
        .expect("the working agreements section heads the prose section");
    assert!(
        !text.contains("\nWorking agreements:\n"),
        "the agreements name the relationship they govern: {text}"
    );
    for bullet in [
        "- If a requested action fails, report the exact failure first, then diagnose within the stated scope.",
        "- Never substitute a proxy run, reduced case, or nearby artifact for the evidence the request names",
        "- Ground causal claims in the source, runtime state, or logs you inspected",
        "- When a conclusion is challenged, re-check the evidence and separate what is observed, inferred, uncertain, and still worth testing.",
        "- A failed or cancelled `modify` leaves the workspace unchanged",
        "- Ask the user only when a decision changes the result",
        "- Report what changed, where, and what was verified, including skipped or failed checks",
        "- When blocked, state the requested action, the exact blocker, the evidence gathered, any state already changed, and the lowest-risk next option.",
    ] {
        assert!(
            agreements.contains(bullet),
            "the working agreements carry {bullet:?}: {agreements}"
        );
    }

    let heading = "User-facing prose:";
    assert!(
        text.contains(&format!("\n\n{heading}\n")),
        "the prose rules are scoped by their heading: {text}"
    );

    let prose = text
        .split(&format!("\n\n{heading}\n"))
        .nth(1)
        .and_then(|tail| {
            tail.split("\n\nCall `finish(success, summary, pins)`")
                .next()
        })
        .expect("the prose rules precede the closing finish line");
    for rule in [
        "- Write every sentence so it stands without the conversation:",
        "- Never use lifecycle labels (`new`, `old`, `current`, `phase 2`) or false definite references",
        "- State evidence as conditions, measurement, result, and conclusion.",
        "- Comments, commit messages, PR text, and artifacts written for the user state behavior, invariants, technical reason, compatibility impact, and validation — never the sequence of attempts.",
    ] {
        assert!(
            prose.contains(rule),
            "the prose rules carry {rule:?}: {prose}"
        );
    }

    // The section ends by naming the writing it governs and excluding a specialist's report to the
    // parent agent, so that report cannot be read as needing to stand without the parent's context.
    let scope_rule = "- These rules govern every sentence written for the user: chat answers, status and blocked reports, generated artifacts, documentation, comments, commit messages, and PR text. A specialist's brief or report back to the parent agent is not user-facing, inherits the parent's context, and follows the shared-context rule instead.";
    assert!(
        prose.trim_end().ends_with(scope_rule),
        "the prose rules close by excluding specialist reports to the parent: {prose}"
    );
}

#[test]
fn main_system_prompt_text_follows_the_core_capabilities() {
    let repo = TempDir::new().unwrap();
    init_git_repo(repo.path());
    fs::write(repo.path().join("AGENTS.md"), "Run cargo test offline.\n").unwrap();

    let cfg = HarnessConfig::new(repo.path().to_path_buf());
    let text_core = CapabilitiesResponse::default();
    let vision_core = CapabilitiesResponse {
        supports_vision: true,
        ..Default::default()
    };
    let text = AgentSession::main_system_prompt_text(&cfg, &text_core);
    let vision = AgentSession::main_system_prompt_text(&cfg, &vision_core);

    assert!(
        text.starts_with(&default_main_system_prompt(false)) && !text.contains("view_image"),
        "a text-only core gets the text contract: {text}"
    );
    assert!(
        vision.starts_with(&default_main_system_prompt(true)) && vision.contains("view_image"),
        "a vision core gets the vision contract: {vision}"
    );
    assert!(text.contains("Run cargo test offline.") && vision.contains("Run cargo test offline."));

    let mut custom = cfg.clone();
    custom.system_prompt = Some("Stay in scope.\n".into());
    custom.load_agents_md = false;
    for capabilities in [&text_core, &vision_core] {
        assert_eq!(
            AgentSession::main_system_prompt_text(&custom, capabilities),
            "Stay in scope.\n",
            "a configured system prompt replaces the default for either core"
        );
    }
}

#[tokio::test]
async fn repository_guidance_reaches_created_continuation_message_zero_until_disabled() {
    #[derive(Default)]
    struct State {
        created_system_text: Vec<String>,
        next_id: AtomicUsize,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let r = req.into_inner();
            let mut st = self.0.lock().unwrap();
            let seq = st.next_id.fetch_add(1, AtomicOrdering::Relaxed);
            let text = r
                .messages
                .first()
                .map(continuation_message_text)
                .unwrap_or_default();
            st.created_system_text.push(text);
            Ok(Response::new(cont_info(&format!("base-{seq}"), "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            Ok(Response::new(cont_info(
                &req.into_inner().continuation_id,
                "",
                100,
            )))
        }

        async fn delete_continuation(
            &self,
            _: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            Ok(Response::new(DeleteContinuationResponse { deleted: true, ..Default::default() }))
        }

        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unimplemented!("session creation does not stream background prefill")
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            _: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            unimplemented!("session creation does not start a turn")
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());
    fs::write(
        repo.path().join("AGENTS.md"),
        "Run cargo test --offline --locked in flare-code/.\n",
    )
    .unwrap();

    let state = Arc::new(Mutex::new(State::default()));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    let mut plain_cfg = cfg.clone();
    plain_cfg.load_agents_md = false;

    let _guided = AgentSession::connect_with_client(cfg, client.clone())
        .await
        .unwrap();
    let _plain = AgentSession::connect_with_client(plain_cfg, client)
        .await
        .unwrap();

    let created = state.lock().unwrap().created_system_text.clone();
    assert_eq!(created.len(), 2);
    assert!(
        created[0].starts_with(&default_main_system_prompt(false)),
        "message 0 keeps the orchestrator contract ahead of the guidance"
    );
    assert!(created[0].contains("Run cargo test --offline --locked in flare-code/."));
    assert!(
        !created[1].contains("Run cargo test --offline --locked in flare-code/."),
        "load_agents_md=false must leave message 0 free of repository guidance"
    );
    assert_eq!(created[1], default_main_system_prompt(false));

    server_task.abort();
}

#[test]
fn redundant_read_guard_counts_parallel_batch_once_and_resets_after_fresh_progress() {
    let mut guard = WorkerProgressGuard::default();
    let full = json!({"path": "src/lib.rs", "start_line": 1, "end_line": 100}).to_string();
    assert!(matches!(
        guard.check_read_before_exec(&full, false),
        RepeatVerdict::Allow
    ));
    guard.record_read_success(&full, "src/lib.rs:1-100 (100 lines)", "L1: fn a() {}");

    // Four overlapping reads inside a single parallel round must count as only 1 strike, never
    // immediately terminating the worker before it sees a nudge.
    let mut struck = false;
    for (s, e) in [(1, 10), (20, 30), (40, 50), (60, 70)] {
        let args = json!({"path": "src/lib.rs", "start_line": s, "end_line": e}).to_string();
        match guard.check_read_before_exec(&args, struck) {
            RepeatVerdict::Nudge(_) => struck = true,
            other => panic!("expected Nudge for parallel batch overlap, got {other:?}"),
        }
    }
    assert_eq!(guard.redundant_read_strikes, 1);

    // Fresh progress on a subsequent round resets the consecutive strike counter.
    guard.reset_redundant_read_strikes();
    assert_eq!(guard.redundant_read_strikes, 0);

    // Four consecutive rounds of redundant reads still terminate cleanly.
    for round in 1..=4 {
        let args = json!({"path": "src/lib.rs", "start_line": round, "end_line": round + 5})
            .to_string();
        let verdict = guard.check_read_before_exec(&args, false);
        if round < 4 {
            assert!(matches!(verdict, RepeatVerdict::Nudge(_)));
        } else {
            assert!(matches!(verdict, RepeatVerdict::Terminate(_)));
        }
    }
}

#[tokio::test]
async fn disables_strict_tools_when_core_lacks_speculative_grammar_delivery_and_rejects_disallowed_tools_cleanly() {
    struct State {
        store: BoundedMockStore,
        trunk_round: usize,
        worker_round: usize,
        trunk_deltas: Vec<(bool, String)>,
        worker_deltas: Vec<(bool, String)>,
        observed_tool_choices: Vec<Option<ToolChoice>>,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            // Core supports strict tool grammars in principle, but lacks in-graph speculative
            // grammar delivery (matching TP deployments such as DeepSeek-V4.1-Flash TP4).
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-tp-dsml".into(),
                max_model_len: 32_768,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: false,
                tool_parser_kind: "dsml".into(),
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 80)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            if self.0.lock().unwrap().store.get(&id) {
                Ok(Response::new(cont_info(&id, "", 80)))
            } else {
                Err(Status::not_found(format!("missing {id}")))
            }
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let deleted = self
                .0
                .lock()
                .unwrap()
                .store
                .delete(&req.into_inner().continuation_id);
            Ok(Response::new(DeleteContinuationResponse { deleted, ..Default::default() }))
        }

        async fn append(
            &self,
            _req: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    let mut st = state.lock().unwrap();
                    st.observed_tool_choices.push(start.tool_choice.clone());
                    let parent = start.parent_continuation_id.clone();
                    if !st.store.get(&parent) {
                        send_session_error(&tx, "not_found", format!("missing {parent}"));
                        continue;
                    }

                    // Without strict grammars, StartTurn must omit TOOL_CHOICE_ALLOWED (so the
                    // server does not abort on out-of-scope tool calls before the harness can
                    // return a recoverable error tool result). Identify worker turns from the
                    // activation delta or worker parent prefix.
                    let is_worker = active_fork_call_id(&start).is_some()
                        || parent.starts_with("worker-");
                    if !is_worker {
                        for m in &start.delta_messages {
                            for p in &m.parts {
                                if let Some(message_part::Part::ToolResult(tr)) = &p.part {
                                    st.trunk_deltas.push((tr.is_error, tr.content.clone()));
                                }
                            }
                        }
                        let r = st.trunk_round;
                        st.trunk_round += 1;
                        let id = st.store.put("trunk");
                        drop(st);
                        match r {
                            // Without strict grammars, the model may try `read` on the main
                            // thread; harness must reject it cleanly and guide it into `explore`.
                            0 => send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "bad-read",
                                    "read",
                                    json!({"path": "lib.rs", "start_line": 1, "end_line": 5})
                                        .to_string(),
                                )],
                                100,
                            ),
                            1 => send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "exp-1",
                                    "scout",
                                    json!({"question": "Inspect lib.rs"}).to_string(),
                                )],
                                120,
                            ),
                            _ => send_text_turn(&tx, &id, "Recovered without strict grammar.", 150),
                        }
                    } else {
                        for m in &start.delta_messages {
                            for p in &m.parts {
                                if let Some(message_part::Part::ToolResult(tr)) = &p.part {
                                    st.worker_deltas.push((tr.is_error, tr.content.clone()));
                                }
                            }
                        }
                        let r = st.worker_round;
                        st.worker_round += 1;
                        let id = st.store.put("worker");
                        drop(st);
                        match r {
                            // Inside `explore`, disallowed `explore`, `edit`, and `modify` calls
                            // must return explicit error guidance instead of crashing the stream.
                            0 => send_tool_call_turn(
                                &tx,
                                &id,
                                vec![
                                    (
                                        0,
                                        "bad-explore",
                                        "scout",
                                        json!({"question": "nested explore"}).to_string(),
                                    ),
                                    (
                                        1,
                                        "bad-edit",
                                        "edit",
                                        json!({"path": "lib.rs", "target": "1", "replacement": "2"})
                                            .to_string(),
                                    ),
                                    (
                                        2,
                                        "bad-mod",
                                        "modify",
                                        json!({"task": "edit lib.rs"}).to_string(),
                                    ),
                                ],
                                130,
                            ),
                            _ => send_finish_turn(
                                &tx,
                                &id,
                                json!({"success": true, "summary": "Inspected lib.rs.", "pins": []}),
                                140,
                            ),
                        }
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(64),
        trunk_round: 0,
        worker_round: 0,
        trunk_deltas: Vec::new(),
        worker_deltas: Vec::new(),
        observed_tool_choices: Vec::new(),
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    let mut events = Vec::new();
    let res = session
        .run_turn(
            "Inspect lib.rs",
            AnswerFormat::None,
            cancel_rx,
            |ev| events.push(ev),
            &AutoAllowApproval,
        )
        .await
        .unwrap();

    assert_eq!(res.text, "Recovered without strict grammar.");
    assert!(
        !events.iter().any(|ev| matches!(
            ev,
            AgentEvent::ToolCall { name, .. } if name == "read"
        ) || matches!(
            ev,
            AgentEvent::ToolResult { card } if card.name == "read"
        ) || matches!(
            ev,
            AgentEvent::WorkerToolCall { .. } | AgentEvent::WorkerToolResult { .. }
        )),
        "out-of-scope tool rejections must stay silent in TUI events: {events:?}"
    );

    let st = state.lock().unwrap();
    assert_eq!(st.store.created_requests.len(), 1);
    assert!(
        st.store.created_requests[0]
            .tools
            .iter()
            .all(|t| !t.strict),
        "all 8 session tools must have strict=false when speculative_grammar_delivery is false"
    );
    assert!(
        st.trunk_deltas[0].0
            && st.trunk_deltas[0]
                .1
                .contains("Tool `read` is not callable on the main thread"),
        "main thread must reject disallowed read cleanly: {:?}",
        st.trunk_deltas[0]
    );
    assert!(
        st.observed_tool_choices.iter().all(Option::is_none),
        "when speculative_grammar_delivery is false, StartTurn must omit TOOL_CHOICE_ALLOWED so Helios does not abort on out-of-scope tool calls: {:?}",
        st.observed_tool_choices
    );
    assert!(
        st.worker_deltas
            .iter()
            .any(|(err, msg)| *err && msg.contains("Tool `scout` is only callable on the main thread")),
        "explore worker must reject nested explore cleanly: {:?}",
        st.worker_deltas
    );
    assert!(
        st.worker_deltas
            .iter()
            .any(|(err, msg)| *err && msg.contains("Tool `edit` is not callable inside a read-only")),
        "explore worker must reject edit cleanly: {:?}",
        st.worker_deltas
    );
    assert!(
        st.worker_deltas
            .iter()
            .any(|(err, msg)| *err && msg.contains("Tool `modify` is only callable on the main thread")),
        "explore worker must reject modify cleanly: {:?}",
        st.worker_deltas
    );

    server_task.abort();
}

#[test]
fn steer_channel_tracks_pending_recall_and_multi_consumer_cursors() {
    let ch = SteerChannel::new();
    let id1 = ch.push("First steer".into());
    let id2 = ch.push("Second steer".into());
    assert_eq!(id1, 1);
    assert_eq!(id2, 2);
    assert_eq!(ch.pending_undelivered().len(), 2);

    // Popping last undelivered removes id2 while leaving id1 pending.
    assert_eq!(ch.pop_last_undelivered().as_deref(), Some("Second steer"));
    assert_eq!(ch.pending_undelivered().len(), 1);

    // Worker 0 and Worker 1 both see id1 via independent cursors; once any worker takes it,
    // id1 is no longer pending or recallable.
    let mut w0 = 0u64;
    let mut w1 = 0u64;
    let mut trunk = 0u64;
    assert_eq!(ch.take_for_worker(&mut w0), vec![(1, "First steer".into())]);
    assert!(ch.pending_undelivered().is_empty());
    assert_eq!(ch.pop_last_undelivered(), None);
    assert_eq!(ch.take_for_worker(&mut w1), vec![(1, "First steer".into())]);

    // A second steer added after workers finish is seen by the trunk with delivered_to_workers=false.
    let id3 = ch.push("Late steer".into());
    assert_eq!(id3, 3);
    let trunk_items = ch.take_for_trunk(&mut trunk);
    assert_eq!(trunk_items.len(), 2);
    assert_eq!(trunk_items[0].text, "First steer");
    assert!(trunk_items[0].delivered_to_workers);
    assert_eq!(trunk_items[1].text, "Late steer");
    assert!(!trunk_items[1].delivered_to_workers);
    assert!(ch.pending_undelivered().is_empty());
}

#[test]
fn steer_channel_tracks_active_workers_for_parallel_esc_and_termination() {
    let ch = SteerChannel::new();
    let baseline = ch.worker_terminate_seq();
    assert!(!ch.terminated_since(baseline));

    let w0 = ch.register_worker(0);
    let w1 = ch.register_worker(0);
    let mut c0 = 0u64;
    let mut c1 = 0u64;
    assert_eq!(ch.latest_pending_for_active_workers(), None);

    let id1 = ch.push("pivot now".into());
    assert_eq!(ch.latest_pending_for_active_workers(), Some(id1));

    // Fast sibling consumes steer #1; global recall queue empties, but active-worker query still
    // reports steer #1 while worker 0 has not consumed it.
    assert_eq!(w1.take_for_worker(&mut c1), vec![(id1, "pivot now".into())]);
    assert!(ch.pending_undelivered().is_empty());
    assert_eq!(ch.latest_pending_for_active_workers(), Some(id1));

    // Once worker 0 consumes steer #1, no active worker has an unread steer.
    assert_eq!(w0.take_for_worker(&mut c0), vec![(id1, "pivot now".into())]);
    assert_eq!(ch.latest_pending_for_active_workers(), None);

    // Dropping a worker unregisters it so a second steer is gated only by remaining active workers.
    let id2 = ch.push("second steer".into());
    assert_eq!(w1.take_for_worker(&mut c1), vec![(id2, "second steer".into())]);
    assert_eq!(ch.latest_pending_for_active_workers(), Some(id2));
    drop(w0);
    assert_eq!(ch.latest_pending_for_active_workers(), None);
    drop(w1);

    ch.terminate_active_workers();
    assert!(ch.terminated_since(baseline));
}

#[tokio::test]
async fn parallel_fanout_steer_broadcasts_to_all_workers_and_informs_trunk_on_return() {
    struct State {
        store: BoundedMockStore,
        trunk_round: usize,
        worker_steered_deltas: Vec<String>,
        trunk_return_deltas: Vec<(i32, String)>,
        held_workers: usize,
    }

    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _req: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 8,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }
        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 60)))
        }
        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if st.store.get(&id) {
                Ok(Response::new(cont_info(&id, "", 60)))
            } else {
                Err(Status::not_found("missing"))
            }
        }
        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let mut st = self.0.lock().unwrap();
            let deleted = st.store.delete(&req.into_inner().continuation_id);
            Ok(Response::new(DeleteContinuationResponse { deleted, ..Default::default() }))
        }
        async fn append(
            &self,
            _req: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        type SessionStream = ServerStream;
        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(16);

            tokio::spawn(async move {
                let first = match inbound.message().await {
                    Ok(Some(ev)) => ev,
                    _ => return,
                };
                let Some(session_client_event::Event::Start(start)) = first.event else {
                    return;
                };
                let is_worker = allowed_tools(&start).contains(&"finish");

                let delta_texts: Vec<(i32, String)> = start
                    .delta_messages
                    .iter()
                    .map(|m| {
                        let s = m
                            .parts
                            .iter()
                            .filter_map(|p| match p.part.as_ref()? {
                                message_part::Part::Text(t) => Some(t.clone()),
                                message_part::Part::ToolResult(tr) => Some(tr.content.clone()),
                                _ => None,
                            })
                            .collect::<Vec<_>>()
                            .join("\n");
                        (m.role, s)
                    })
                    .collect();
                let combined: String = delta_texts
                    .iter()
                    .map(|(_, s)| s.as_str())
                    .collect::<Vec<_>>()
                    .join("\n");

                if is_worker {
                    if !combined.contains("Focus on error paths only") {
                        // Hold all 4 workers open on their initial turn until the steer cancels them.
                        {
                            let mut st = state.lock().unwrap();
                            st.held_workers += 1;
                        }
                        let _ = tx.try_send(Ok(SessionServerEvent {
                            sequence: 1,
                            event: Some(session_server_event::Event::Started(TurnStarted {
                                turn_id: "worker-hold".into(),
                                prompt_tokens: 100,
                                reused_tokens: 80,
                                speculative_grammar_active: true,
                                parent_prefix_tokens: 80,
                            })),
                        }));
                        tokio::time::sleep(Duration::from_secs(3)).await;
                    } else {
                        let cont_id = {
                            let mut st = state.lock().unwrap();
                            st.worker_steered_deltas.push(combined);
                            st.store.put("worker")
                        };
                        send_finish_turn(
                            &tx,
                            &cont_id,
                            json!({
                                "success": true,
                                "summary": "Audited error paths per steer.",
                                "pins": []
                            }),
                            120,
                        );
                    }
                } else {
                    let (round, cont_id) = {
                        let mut st = state.lock().unwrap();
                        let r = st.trunk_round;
                        st.trunk_round += 1;
                        if r == 1 {
                            st.trunk_return_deltas = delta_texts;
                        }
                        let c = st.store.put("trunk");
                        (r, c)
                    };
                    if round == 0 {
                        let calls = (1..=4u32)
                            .map(|i| {
                                (
                                    i - 1,
                                    format!("exp-{i}"),
                                    "scout".to_owned(),
                                    json!({
                                        "question": format!("Inspect module {i}")
                                    })
                                    .to_string(),
                                )
                            })
                            .collect::<Vec<_>>();
                        let borrowed: Vec<(u32, &str, &str, String)> = calls
                            .iter()
                            .map(|(idx, id, name, args)| {
                                (*idx, id.as_str(), name.as_str(), args.clone())
                            })
                            .collect();
                        send_tool_call_turn(&tx, &cont_id, borrowed, 100);
                    } else {
                        send_text_turn(&tx, &cont_id, "Verified all 4 error-path reports.", 180);
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(64),
        trunk_round: 0,
        worker_steered_deltas: Vec::new(),
        trunk_return_deltas: Vec::new(),
        held_workers: 0,
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    let steer = SteerChannel::new();
    let steer_bg = steer.clone();
    let state_bg = state.clone();
    tokio::spawn(async move {
        // Wait until all 4 parallel workers are actively streaming, then send one steer.
        for _ in 0..200 {
            if state_bg.lock().unwrap().held_workers == 4 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        steer_bg.push("Focus on error paths only".into());
    });

    let mut events = Vec::new();
    let res = session
        .run_turn_steerable(
            "Inspect all 4 modules",
            AnswerFormat::None,
            cancel_rx,
            Some(steer),
            |ev| events.push(ev),
            &AutoAllowApproval,
        )
        .await
        .unwrap();

    assert_eq!(res.text, "Verified all 4 error-path reports.");

    let worker_steered_events: Vec<(u32, u64)> = events
        .iter()
        .filter_map(|e| match e {
            AgentEvent::WorkerSteered {
                worker_index,
                steer_id,
                message,
                ..
            } if message == "Focus on error paths only" => Some((*worker_index, *steer_id)),
            _ => None,
        })
        .collect();
    assert_eq!(
        worker_steered_events.len(),
        4,
        "all 4 parallel workers must receive the steer: {worker_steered_events:?}"
    );
    assert!(
        worker_steered_events.iter().all(|(_, sid)| *sid == 1),
        "all 4 WorkerSteered events must share steer_id=1"
    );

    let st = state.lock().unwrap();
    assert_eq!(st.worker_steered_deltas.len(), 4);
    assert!(
        st.worker_steered_deltas
            .iter()
            .all(|d| d.contains("[USER STEER]") && d.contains("Focus on error paths only")),
        "every worker must receive the [USER STEER] guidance"
    );
    assert!(
        st.trunk_return_deltas.iter().any(|(role, text)| {
            *role == Role::User as i32
                && text.contains("Mid-transaction user steer")
                && text.contains("may or may not have fully addressed")
                && text.contains("Focus on error paths only")
        }),
        "trunk must be informed of the mid-transaction worker steer on return: {:?}",
        st.trunk_return_deltas
    );

    server_task.abort();
}

#[tokio::test]
async fn worker_tool_batch_skips_unstarted_calls_on_steer_and_preserves_overlay_until_finish() {
    struct State {
        store: BoundedMockStore,
        trunk_round: usize,
        worker_round: usize,
        worker_round1_deltas: Vec<(i32, String)>,
        trunk_return_deltas: Vec<(i32, String)>,
    }

    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _req: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }
        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 60)))
        }
        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if st.store.get(&id) {
                Ok(Response::new(cont_info(&id, "", 60)))
            } else {
                Err(Status::not_found("missing"))
            }
        }
        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let mut st = self.0.lock().unwrap();
            Ok(Response::new(DeleteContinuationResponse {
                deleted: st.store.delete(&req.into_inner().continuation_id),
                ..Default::default()
            }))
        }
        async fn append(
            &self,
            _req: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }
        type SessionStream = ServerStream;
        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(16);

            tokio::spawn(async move {
                let first = match inbound.message().await {
                    Ok(Some(ev)) => ev,
                    _ => return,
                };
                let Some(session_client_event::Event::Start(start)) = first.event else {
                    return;
                };
                let is_worker = allowed_tools(&start).contains(&"finish");

                let delta_texts: Vec<(i32, String)> = start
                    .delta_messages
                    .iter()
                    .map(|m| {
                        let s = m
                            .parts
                            .iter()
                            .filter_map(|p| match p.part.as_ref()? {
                                message_part::Part::Text(t) => Some(t.clone()),
                                message_part::Part::ToolResult(tr) => Some(tr.content.clone()),
                                _ => None,
                            })
                            .collect::<Vec<_>>()
                            .join("\n");
                        (m.role, s)
                    })
                    .collect();

                if is_worker {
                    let (wround, cont_id) = {
                        let mut st = state.lock().unwrap();
                        let r = st.worker_round;
                        st.worker_round += 1;
                        if r == 1 {
                            st.worker_round1_deltas = delta_texts;
                        }
                        let c = st.store.put("worker");
                        (r, c)
                    };
                    if wround == 0 {
                        // First tool runs ~120ms so steer arrives mid-execution; second tool must be skipped.
                        send_tool_call_turn(
                            &tx,
                            &cont_id,
                            vec![
                                (
                                    0,
                                    "w-sh",
                                    "shell",
                                    json!({ "command": "sleep 0.12 && echo ok" }).to_string(),
                                ),
                                (
                                    1,
                                    "w-skip",
                                    "write",
                                    json!({
                                        "path": "should_be_skipped.txt",
                                        "content": "stale\n"
                                    })
                                    .to_string(),
                                ),
                            ],
                            110,
                        );
                    } else if wround == 1 {
                        send_tool_call_turn(
                            &tx,
                            &cont_id,
                            vec![(
                                0,
                                "w-steered",
                                "write",
                                json!({
                                    "path": "steered_target.txt",
                                    "content": "updated per steer\n"
                                })
                                .to_string(),
                            )],
                            130,
                        );
                    } else {
                        send_finish_turn(
                            &tx,
                            &cont_id,
                            json!({
                                "success": true,
                                "summary": "Wrote steered_target.txt instead.",
                                "pins": []
                            }),
                            140,
                        );
                    }
                } else {
                    let (tround, cont_id) = {
                        let mut st = state.lock().unwrap();
                        let r = st.trunk_round;
                        st.trunk_round += 1;
                        if r == 1 {
                            st.trunk_return_deltas = delta_texts;
                        }
                        let c = st.store.put("trunk");
                        (r, c)
                    };
                    if tround == 0 {
                        send_tool_call_turn(
                            &tx,
                            &cont_id,
                            vec![(
                                0,
                                "m-1",
                                "modify",
                                json!({ "task": "Create output file" }).to_string(),
                            )],
                            90,
                        );
                    } else {
                        send_text_turn(&tx, &cont_id, "Done with steered_target.txt.", 160);
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(64),
        trunk_round: 0,
        worker_round: 0,
        worker_round1_deltas: Vec::new(),
        trunk_return_deltas: Vec::new(),
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    let steer = SteerChannel::new();
    let steer_bg = steer.clone();

    let res = session
        .run_turn_steerable(
            "Create output file",
            AnswerFormat::None,
            cancel_rx,
            Some(steer),
            move |ev| {
                if matches!(ev, AgentEvent::WorkerToolCall { ref name, .. } if name == "shell") {
                    let s = steer_bg.clone();
                    tokio::spawn(async move {
                        tokio::time::sleep(Duration::from_millis(25)).await;
                        s.push("Write steered_target.txt instead".into());
                    });
                }
            },
            &AutoAllowApproval,
        )
        .await
        .unwrap();

    assert_eq!(res.text, "Done with steered_target.txt.");
    assert!(
        !repo.path().join("should_be_skipped.txt").exists(),
        "second unstarted tool call in batch must be skipped when steer arrives during first tool"
    );
    assert_eq!(
        fs::read_to_string(repo.path().join("steered_target.txt")).unwrap(),
        "updated per steer\n"
    );

    let st = state.lock().unwrap();
    assert!(
        st.worker_round1_deltas
            .iter()
            .any(|(role, t)| *role == Role::Tool as i32 && t.contains("Skipped because the user sent mid-transaction steering")),
        "worker must receive synthetic skip result for unstarted batch tool: {:?}",
        st.worker_round1_deltas
    );
    assert!(
        st.worker_round1_deltas
            .iter()
            .any(|(role, t)| *role == Role::User as i32 && t.contains("Write steered_target.txt instead")),
        "worker must receive the user steer right after the tool boundary: {:?}",
        st.worker_round1_deltas
    );
    assert!(
        st.trunk_return_deltas
            .iter()
            .any(|(role, t)| *role == Role::User as i32 && t.contains("Mid-transaction user steer") && t.contains("Write steered_target.txt instead")),
        "trunk must be informed of the mid-transaction steer when modify returns: {:?}",
        st.trunk_return_deltas
    );

    server_task.abort();
}

#[tokio::test]
async fn esc_cancel_atomically_discards_parallel_modify_overlays_even_if_sibling_succeeded() {
    struct State {
        store: BoundedMockStore,
        trunk_round: usize,
        fast_worker_finished: bool,
        slow_worker_held: bool,
    }

    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _req: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }
        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 60)))
        }
        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if st.store.get(&id) {
                Ok(Response::new(cont_info(&id, "", 60)))
            } else {
                Err(Status::not_found("missing"))
            }
        }
        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let mut st = self.0.lock().unwrap();
            Ok(Response::new(DeleteContinuationResponse {
                deleted: st.store.delete(&req.into_inner().continuation_id),
                ..Default::default()
            }))
        }
        async fn append(
            &self,
            _req: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }
        type SessionStream = ServerStream;
        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(16);

            tokio::spawn(async move {
                let first = match inbound.message().await {
                    Ok(Some(ev)) => ev,
                    _ => return,
                };
                let Some(session_client_event::Event::Start(start)) = first.event else {
                    return;
                };
                let is_worker = allowed_tools(&start).contains(&"finish");
                let combined: String = start
                    .delta_messages
                    .iter()
                    .flat_map(|m| m.parts.iter())
                    .filter_map(|p| match p.part.as_ref()? {
                        message_part::Part::Text(t) => Some(t.as_str()),
                        message_part::Part::ToolResult(tr) => Some(tr.content.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");

                if is_worker {
                    if combined.contains("HANDLE ONLY THIS ASSIGNMENT: fast task") {
                        let cont_id = {
                            let mut st = state.lock().unwrap();
                            st.store.put("worker-fast")
                        };
                        send_tool_call_turn(
                            &tx,
                            &cont_id,
                            vec![(
                                0,
                                "w-fast",
                                "write",
                                json!({
                                    "path": "fast_sibling.txt",
                                    "content": "must not commit on Esc\n"
                                })
                                .to_string(),
                            )],
                            100,
                        );
                    } else if combined.contains("Wrote fast_sibling.txt") {
                        let cont_id = {
                            let mut st = state.lock().unwrap();
                            st.fast_worker_finished = true;
                            st.store.put("worker-fast")
                        };
                        send_finish_turn(
                            &tx,
                            &cont_id,
                            json!({
                                "success": true,
                                "summary": "Fast sibling wrote file.",
                                "pins": []
                            }),
                            110,
                        );
                    } else {
                        {
                            let mut st = state.lock().unwrap();
                            st.slow_worker_held = true;
                        }
                        let _ = tx.try_send(Ok(SessionServerEvent {
                            sequence: 1,
                            event: Some(session_server_event::Event::Started(TurnStarted {
                                turn_id: "slow-hold".into(),
                                prompt_tokens: 100,
                                reused_tokens: 80,
                                speculative_grammar_active: true,
                                parent_prefix_tokens: 80,
                            })),
                        }));
                        tokio::time::sleep(Duration::from_secs(3)).await;
                    }
                } else {
                    let cont_id = {
                        let mut st = state.lock().unwrap();
                        st.trunk_round += 1;
                        st.store.put("trunk")
                    };
                    send_tool_call_turn(
                        &tx,
                        &cont_id,
                        vec![
                            (
                                0,
                                "m-fast",
                                "modify",
                                json!({ "task": "fast task" }).to_string(),
                            ),
                            (
                                1,
                                "m-slow",
                                "modify",
                                json!({ "task": "slow task" }).to_string(),
                            ),
                        ],
                        90,
                    );
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(64),
        trunk_round: 0,
        fast_worker_finished: false,
        slow_worker_held: false,
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (cancel_tx, cancel_rx) = watch::channel(false);
    let state_bg = state.clone();
    tokio::spawn(async move {
        for _ in 0..200 {
            let ready = {
                let st = state_bg.lock().unwrap();
                st.fast_worker_finished && st.slow_worker_held
            };
            if ready {
                tokio::time::sleep(Duration::from_millis(25)).await;
                let _ = cancel_tx.send(true);
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    });

    let res = session
        .run_turn_steerable(
            "Run two parallel edits",
            AnswerFormat::None,
            cancel_rx,
            Some(SteerChannel::new()),
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .unwrap();

    assert!(res.cancelled, "turn must report cancelled on Esc");
    assert!(
        !repo.path().join("fast_sibling.txt").exists(),
        "atomic Esc rollback must discard uncommitted CoW overlays even for siblings that finished before cancel"
    );

    server_task.abort();
}

#[tokio::test]
async fn premature_zero_tool_finish_reprompts_worker_until_it_inspects_workspace() {
    struct State {
        store: BoundedMockStore,
        trunk_round: usize,
        worker_round: usize,
        reprompt_seen: bool,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _req: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: false,
                ..Default::default()
            }))
        }
        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 60)))
        }
        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if st.store.get(&id) {
                Ok(Response::new(cont_info(&id, "", 60)))
            } else {
                Err(Status::not_found("missing"))
            }
        }
        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let mut st = self.0.lock().unwrap();
            Ok(Response::new(DeleteContinuationResponse {
                deleted: st.store.delete(&req.into_inner().continuation_id),
                ..Default::default()
            }))
        }
        async fn append(
            &self,
            _req: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }
        type SessionStream = ServerStream;
        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(16);
            tokio::spawn(async move {
                let first = match inbound.message().await {
                    Ok(Some(ev)) => ev,
                    _ => return,
                };
                let Some(session_client_event::Event::Start(start)) = first.event else {
                    return;
                };
                let is_worker = active_fork_call_id(&start).is_some()
                    || start.parent_continuation_id.starts_with("worker-");
                let delta = extract_delta_text(&start);

                if is_worker {
                    let (wround, id) = {
                        let mut st = state.lock().unwrap();
                        if delta.contains("You are NOW INSIDE the freshly opened read-only scout workspace")
                        {
                            st.reprompt_seen = true;
                        }
                        let r = st.worker_round;
                        st.worker_round += 1;
                        (r, st.store.put("worker"))
                    };
                    match wround {
                        // Round 0: worker mistakenly tries to close immediately with 0 tools.
                        0 => send_finish_turn(
                            &tx,
                            &id,
                            json!({
                                "success": false,
                                "summary": "Closing the dangling read-only transaction with no findings.",
                                "pins": []
                            }),
                            110,
                        ),
                        // Round 1: after reprompt, worker actually reads lib.rs.
                        1 => send_tool_call_turn(
                            &tx,
                            &id,
                            vec![(
                                0,
                                "r-1",
                                "read",
                                json!({"path": "lib.rs", "start_line": 1, "end_line": 5})
                                    .to_string(),
                            )],
                            130,
                        ),
                        // Round 2: worker finishes with real findings.
                        _ => send_finish_turn(
                            &tx,
                            &id,
                            json!({
                                "success": true,
                                "summary": "Read lib.rs and confirmed its contents.",
                                "pins": []
                            }),
                            150,
                        ),
                    }
                } else {
                    let (tround, id) = {
                        let mut st = state.lock().unwrap();
                        let r = st.trunk_round;
                        st.trunk_round += 1;
                        (r, st.store.put("trunk"))
                    };
                    if tround == 0 {
                        send_tool_call_turn(
                            &tx,
                            &id,
                            vec![(
                                0,
                                "exp-1",
                                "scout",
                                json!({"question": "Inspect lib.rs"}).to_string(),
                            )],
                            90,
                        );
                    } else {
                        send_text_turn(&tx, &id, "Inspected lib.rs after worker reprompt.", 170);
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(64),
        trunk_round: 0,
        worker_round: 0,
        reprompt_seen: false,
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    let res = session
        .run_turn(
            "Inspect lib.rs",
            AnswerFormat::None,
            cancel_rx,
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .unwrap();

    assert_eq!(res.text, "Inspected lib.rs after worker reprompt.");
    let st = state.lock().unwrap();
    assert!(st.reprompt_seen, "worker must be reprompted on premature zero-tool finish");
    assert_eq!(st.worker_round, 3, "worker must run reprompted read before finishing");

    server_task.abort();
}

#[tokio::test]
async fn steer_after_single_shell_append_avoids_exact_prefix_bpe_boundary_violation() {
    struct State {
        store: BoundedMockStore,
        trunk_round: usize,
        worker_round: usize,
        append_count: usize,
        steered_on_append_exact: Option<bool>,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _req: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }
        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 60)))
        }
        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if st.store.get(&id) {
                Ok(Response::new(cont_info(&id, "", 60)))
            } else {
                Err(Status::not_found("missing"))
            }
        }
        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let mut st = self.0.lock().unwrap();
            Ok(Response::new(DeleteContinuationResponse {
                deleted: st.store.delete(&req.into_inner().continuation_id),
                ..Default::default()
            }))
        }
        async fn append(
            &self,
            req: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            let mut stream = req.into_inner();
            while let Some(Ok(_)) = stream.next().await {}
            let id = {
                let mut st = self.0.lock().unwrap();
                st.append_count += 1;
                st.store.put("append")
            };
            Ok(Response::new(AppendResponse {
                continuation: Some(cont_info(&id, "", 140)),
                prompt_tokens: 140,
                reused_tokens: 120,
                elapsed_ms: 5,
            }))
        }
        type SessionStream = ServerStream;
        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(16);
            tokio::spawn(async move {
                let first = match inbound.message().await {
                    Ok(Some(ev)) => ev,
                    _ => return,
                };
                let Some(session_client_event::Event::Start(start)) = first.event else {
                    return;
                };
                let is_worker = allowed_tools(&start).contains(&"finish");
                let delta = extract_delta_text(&start);

                if is_worker {
                    // Simulate DeepSeek V4.1's `</tool_result>` + `\n\n` BPE merge: appending a
                    // non-empty User delta onto an `Append` continuation with
                    // `require_exact_prefix = true` must fail with `failed_precondition`.
                    if start.parent_continuation_id.starts_with("append-")
                        && !start.delta_messages.is_empty()
                    {
                        {
                            let mut st = state.lock().unwrap();
                            st.steered_on_append_exact = Some(start.require_exact_prefix);
                        }
                        if start.require_exact_prefix {
                            send_session_error(
                                &tx,
                                "failed_precondition",
                                "exact continuation prefix violated: matched 139 of 140 required parent tokens".into(),
                            );
                            return;
                        }
                    }

                    let (wround, id) = {
                        let mut st = state.lock().unwrap();
                        let r = st.worker_round;
                        st.worker_round += 1;
                        (r, st.store.put("worker"))
                    };
                    if wround == 0 {
                        // Single shell command triggers Append RPC.
                        send_tool_call_turn(
                            &tx,
                            &id,
                            vec![(
                                0,
                                "sh-1",
                                "shell",
                                json!({"command": "echo hi"}).to_string(),
                            )],
                            110,
                        );
                    } else if !delta.contains("Change direction after shell") {
                        // Hold open on the post-Append turn so the steer arrives mid-stream while
                        // `current_cont_id` is `append-*`.
                        let _ = tx.try_send(Ok(SessionServerEvent {
                            sequence: 1,
                            event: Some(session_server_event::Event::Started(TurnStarted {
                                turn_id: "post-append-hold".into(),
                                prompt_tokens: 140,
                                reused_tokens: 140,
                                speculative_grammar_active: true,
                                parent_prefix_tokens: 140,
                            })),
                        }));
                        tokio::time::sleep(Duration::from_secs(3)).await;
                    } else {
                        send_finish_turn(
                            &tx,
                            &id,
                            json!({
                                "success": true,
                                "summary": "Applied steer cleanly after Append.",
                                "pins": []
                            }),
                            160,
                        );
                    }
                } else {
                    let (tround, id) = {
                        let mut st = state.lock().unwrap();
                        let r = st.trunk_round;
                        st.trunk_round += 1;
                        (r, st.store.put("trunk"))
                    };
                    if tround == 0 {
                        send_tool_call_turn(
                            &tx,
                            &id,
                            vec![(
                                0,
                                "exp-append",
                                "scout",
                                json!({"question": "Run shell check"}).to_string(),
                            )],
                            90,
                        );
                    } else {
                        send_text_turn(&tx, &id, "Post-append steer succeeded.", 180);
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(64),
        trunk_round: 0,
        worker_round: 0,
        append_count: 0,
        steered_on_append_exact: None,
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    let steer = SteerChannel::new();
    let steer_bg = steer.clone();

    let res = session
        .run_turn_steerable(
            "Run shell check",
            AnswerFormat::None,
            cancel_rx,
            Some(steer),
            move |ev| {
                if matches!(ev, AgentEvent::WorkerToolResult { ref card, .. } if card.name == "shell")
                {
                    let s = steer_bg.clone();
                    tokio::spawn(async move {
                        tokio::time::sleep(Duration::from_millis(40)).await;
                        s.push("Change direction after shell".into());
                    });
                }
            },
            &AutoAllowApproval,
        )
        .await
        .unwrap();

    assert_eq!(res.text, "Post-append steer succeeded.");
    let st = state.lock().unwrap();
    assert_eq!(st.append_count, 1);
    assert_eq!(
        st.steered_on_append_exact,
        Some(false),
        "steering on top of an Append continuation must relax require_exact_prefix"
    );

    server_task.abort();
}

#[tokio::test]
async fn concurrent_btw_forks_from_active_worker_trunk_continuation_and_pins_until_done() {
    struct State {
        store: BoundedMockStore,
        trunk_round: usize,
        modify_round: usize,
        modify_parent: Option<String>,
        btw_start: Option<StartTurn>,
        deleted_ids: Vec<String>,
        trunk_r0_id: Option<String>,
        trunk_r0_live_when_trunk_finished: Option<bool>,
    }
    struct MockSvc {
        state: Arc<Mutex<State>>,
        modify_entered: Arc<tokio::sync::Notify>,
        release_modify: Arc<tokio::sync::Notify>,
        btw_entered: Arc<tokio::sync::Notify>,
        release_btw: Arc<tokio::sync::Notify>,
    }

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-dsml".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                tool_parser_kind: "dsml".into(),
                ..Default::default()
            }))
        }
        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.state.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 60)))
        }
        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.state.lock().unwrap();
            if st.store.get(&id) {
                Ok(Response::new(cont_info(&id, "", 60)))
            } else {
                Err(Status::not_found("missing"))
            }
        }
        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.state.lock().unwrap();
            let deleted = st.store.delete(&id);
            if deleted {
                st.deleted_ids.push(id);
            }
            Ok(Response::new(DeleteContinuationResponse { deleted, ..Default::default() }))
        }
        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unreachable!()
        }
        type SessionStream = ServerStream;
        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.state.clone();
            let modify_entered = self.modify_entered.clone();
            let release_modify = self.release_modify.clone();
            let btw_entered = self.btw_entered.clone();
            let release_btw = self.release_btw.clone();
            let (tx, rx) = mpsc::channel(16);
            tokio::spawn(async move {
                let first = match inbound.message().await {
                    Ok(Some(ev)) => ev,
                    _ => return,
                };
                let Some(session_client_event::Event::Start(start)) = first.event else {
                    return;
                };
                let tools = allowed_tools(&start);
                let delta = extract_delta_text(&start);

                if tools.contains(&"edit") {
                    // Active `modify` worker: hold open on round 0 so `/btw` runs concurrently off
                    // the exact same trunk continuation, then execute one `read` before `finish`
                    // so the premature-finish guard passes cleanly.
                    let mround = {
                        let mut st = state.lock().unwrap();
                        let r = st.modify_round;
                        st.modify_round += 1;
                        if r == 0 {
                            st.modify_parent = Some(start.parent_continuation_id.clone());
                        }
                        r
                    };
                    if mround == 0 {
                        modify_entered.notify_one();
                        release_modify.notified().await;
                        let id = state.lock().unwrap().store.put("mod");
                        send_tool_call_turn(
                            &tx,
                            &id,
                            vec![(
                                0,
                                "rd-mod",
                                "read",
                                json!({"path": "lib.rs", "start_line": 1, "end_line": 5}).to_string(),
                            )],
                            115,
                        );
                    } else {
                        let id = state.lock().unwrap().store.put("mod");
                        send_finish_turn(
                            &tx,
                            &id,
                            json!({
                                "success": true,
                                "summary": "Inspected lib.rs; no edits needed.",
                                "pins": []
                            }),
                            130,
                        );
                    }
                } else if delta.contains("[SIDE QUESTION (/btw)") {
                    // Concurrent `/btw` worker: record its exact StartTurn and stay open until the
                    // main turn completes and attempts to retire `trunk_r0`.
                    {
                        let mut st = state.lock().unwrap();
                        st.btw_start = Some(start.clone());
                    }
                    btw_entered.notify_one();
                    release_btw.notified().await;
                    let id = state.lock().unwrap().store.put("btw");
                    send_finish_turn(
                        &tx,
                        &id,
                        json!({
                            "success": true,
                            "summary": "lib.rs exports add().",
                            "pins": [
                                {"path": "lib.rs", "start_line": 1, "end_line": 1, "note": "add function"}
                            ]
                        }),
                        135,
                    );
                } else {
                    let (tround, id) = {
                        let mut st = state.lock().unwrap();
                        let r = st.trunk_round;
                        st.trunk_round += 1;
                        let id = st.store.put("trunk");
                        if r == 0 {
                            st.trunk_r0_id = Some(id.clone());
                        }
                        (r, id)
                    };
                    if tround == 0 {
                        send_tool_call_turn(
                            &tx,
                            &id,
                            vec![(
                                0,
                                "mod-1",
                                "modify",
                                json!({"task": "Inspect lib.rs"}).to_string(),
                            )],
                            100,
                        );
                    } else {
                        send_text_turn(&tx, &id, "Main turn finished.", 160);
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(64),
        trunk_round: 0,
        modify_round: 0,
        modify_parent: None,
        btw_start: None,
        deleted_ids: Vec::new(),
        trunk_r0_id: None,
        trunk_r0_live_when_trunk_finished: None,
    }));
    let modify_entered = Arc::new(tokio::sync::Notify::new());
    let release_modify = Arc::new(tokio::sync::Notify::new());
    let btw_entered = Arc::new(tokio::sync::Notify::new());
    let release_btw = Arc::new(tokio::sync::Notify::new());

    let (_addr, client, server_task) = spawn_mock_service(MockSvc {
        state: state.clone(),
        modify_entered: modify_entered.clone(),
        release_modify: release_modify.clone(),
        btw_entered: btw_entered.clone(),
        release_btw: release_btw.clone(),
    })
    .await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let btw_handle = session.btw_handle();
    let (_main_cancel_tx, main_cancel_rx) = watch::channel(false);
    let (_btw_cancel_tx, btw_cancel_rx) = watch::channel(false);

    let main_task = tokio::spawn(async move {
        let res = session
            .run_turn(
                "Run modify task",
                AnswerFormat::None,
                main_cancel_rx,
                |_| {},
                &AutoAllowApproval,
            )
            .await
            .unwrap();
        (session, res)
    });

    // Wait until the active `modify` worker has forked from trunk round 0.
    modify_entered.notified().await;

    // Launch `/btw` concurrently while the `modify` worker is still running.
    let btw_task = tokio::spawn(async move {
        btw_handle
            .run_btw(
                "What does lib.rs export?",
                btw_cancel_rx,
                None,
                |_| {},
                &AutoAllowApproval,
            )
            .await
            .unwrap()
    });
    btw_entered.notified().await;

    // Now let the `modify` worker and main turn finish while `/btw` is STILL pinned on `trunk_r0`.
    release_modify.notify_one();
    let (session, main_res) = main_task.await.unwrap();
    assert_eq!(main_res.text, "Main turn finished.");

    // Verify `trunk_r0` is STILL alive (pin prevented premature ephemeral deletion).
    {
        let mut st = state.lock().unwrap();
        let trunk_r0 = st.trunk_r0_id.clone().unwrap();
        st.trunk_r0_live_when_trunk_finished = Some(st.store.get(&trunk_r0));
    }

    // Release `/btw` and verify it completes with hydrated pins and triggers deferred deletion.
    release_btw.notify_one();
    let btw_res = btw_task.await.unwrap();
    assert!(btw_res.success);
    assert_eq!(btw_res.summary, "lib.rs exports add().");
    assert_eq!(btw_res.pins.len(), 1);
    assert!(btw_res.pins[0].snippet.contains("L1:"));

    let st = state.lock().unwrap();
    let trunk_r0 = st.trunk_r0_id.as_ref().unwrap();
    assert_eq!(
        st.modify_parent.as_deref(),
        Some(trunk_r0.as_str()),
        "modify worker must fork from trunk round 0"
    );
    let btw_start = st.btw_start.as_ref().expect("/btw must have started");
    assert_eq!(
        btw_start.parent_continuation_id, *trunk_r0,
        "/btw must fork from the exact same trunk continuation as the active worker, not the worker"
    );
    assert!(
        btw_start.require_exact_prefix,
        "concurrent mid-turn /btw must preserve exact KV prefix sharing off trunk"
    );
    assert_eq!(
        btw_start.delta_messages[0].role,
        Role::Tool as i32,
        "concurrent /btw must close the active turn's pending tool call before the side question"
    );
    assert_eq!(
        btw_start.delta_messages[1].role,
        Role::User as i32,
        "side question must follow the closed tool call as Role::User"
    );
    assert_eq!(
        st.trunk_r0_live_when_trunk_finished,
        Some(true),
        "ephemeral trunk continuation must stay pinned while /btw is running"
    );
    assert!(
        st.deleted_ids.contains(trunk_r0),
        "deferred delete must clean up ephemeral trunk continuation once /btw finishes: {:?}",
        st.deleted_ids
    );
    // Main session transcript must not contain the `/btw` question or answer.
    let transcript_blob: String = session
        .session_record()
        .transcript_fallback
        .iter()
        .map(|m| m.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !transcript_blob.contains("What does lib.rs export?")
            && !transcript_blob.contains("lib.rs exports add()"),
        "/btw must not mutate main session transcript: {transcript_blob:?}"
    );

    server_task.abort();
}

#[tokio::test]
async fn vision_worker_views_image_and_expands_image_pins_to_main_thread() {
    fn tiny_png(w: u32, h: u32) -> Vec<u8> {
        let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        out.extend_from_slice(&13u32.to_be_bytes());
        out.extend_from_slice(b"IHDR");
        out.extend_from_slice(&w.to_be_bytes());
        out.extend_from_slice(&h.to_be_bytes());
        out.extend_from_slice(&[8, 2, 0, 0, 0]);
        out.extend_from_slice(&0u32.to_be_bytes());
        out
    }

    struct State {
        store: BoundedMockStore,
        trunk_round: usize,
        explore_round: usize,
        modify_round: usize,
        worker_saw_explore_images: Vec<String>,
        worker_saw_modify_overlay_images: Vec<String>,
        trunk_saw_explore_pin_images: Vec<String>,
        trunk_saw_modify_pin_images: Vec<String>,
    }
    struct MockSvc(Arc<Mutex<State>>);

    fn extract_tool_images(start: &StartTurn) -> Vec<String> {
        let mut out = Vec::new();
        for msg in &start.delta_messages {
            for part in &msg.parts {
                if let Some(message_part::Part::ToolResult(tr)) = &part.part {
                    out.extend(tr.image_urls.iter().cloned());
                }
            }
        }
        out
    }

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-vlm".into(),
                max_model_len: 32_768,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                tool_parser_kind: "dsml".into(),
                supports_vision: true,
                max_image_bytes: 4 * 1024 * 1024,
                max_images_per_prompt: 16,
                ..Default::default()
            }))
        }
        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 80)))
        }
        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if st.store.get(&id) {
                Ok(Response::new(cont_info(&id, "", 80)))
            } else {
                Err(Status::not_found("missing"))
            }
        }
        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let mut st = self.0.lock().unwrap();
            Ok(Response::new(DeleteContinuationResponse {
                deleted: st.store.delete(&req.into_inner().continuation_id),
                ..Default::default()
            }))
        }
        async fn append(
            &self,
            req: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            let mut stream = req.into_inner();
            while let Some(Ok(_)) = stream.next().await {}
            let id = self.0.lock().unwrap().store.put("append");
            Ok(Response::new(AppendResponse {
                continuation: Some(cont_info(&id, "", 120)),
                prompt_tokens: 120,
                reused_tokens: 100,
                elapsed_ms: 4,
            }))
        }
        type SessionStream = ServerStream;
        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(16);
            tokio::spawn(async move {
                let first = match inbound.message().await {
                    Ok(Some(ev)) => ev,
                    _ => return,
                };
                let Some(session_client_event::Event::Start(start)) = first.event else {
                    return;
                };
                let tools = allowed_tools(&start);
                let imgs = extract_tool_images(&start);

                if tools.contains(&"edit") {
                    assert!(
                        tools.contains(&"view_image"),
                        "modify allowlist on vision core must include view_image: {tools:?}"
                    );
                    let (mround, id) = {
                        let mut st = state.lock().unwrap();
                        let r = st.modify_round;
                        st.modify_round += 1;
                        if r == 2 {
                            st.worker_saw_modify_overlay_images = imgs;
                        }
                        (r, st.store.put("mod"))
                    };
                    if mround == 0 {
                        // Generate a fresh PNG inside the worker's isolated overlay via python/shell.
                        send_tool_call_turn(
                            &tx,
                            &id,
                            vec![(
                                0,
                                "sh-gen",
                                "shell",
                                json!({
                                    "command": "python3 -c \"import struct; open('after.png','wb').write(b'\\x89PNG\\r\\n\\x1a\\n' + struct.pack('>I4sII5BI', 13, b'IHDR', 7, 9, 8, 2, 0, 0, 0, 0))\""
                                })
                                .to_string(),
                            )],
                            110,
                        );
                    } else if mround == 1 {
                        // Inspect the newly generated PNG inside the overlay before finishing.
                        send_tool_call_turn(
                            &tx,
                            &id,
                            vec![(
                                0,
                                "vi-mod",
                                "view_image",
                                json!({"path": "after.png"}).to_string(),
                            )],
                            130,
                        );
                    } else {
                        send_finish_turn(
                            &tx,
                            &id,
                            json!({
                                "success": true,
                                "summary": "Generated after.png and verified visually.",
                                "pins": [],
                                "image_pins": [
                                    {"path": "after.png", "note": "updated render"}
                                ]
                            }),
                            150,
                        );
                    }
                } else if tools.contains(&"finish") {
                    assert!(
                        tools.contains(&"view_image"),
                        "explore allowlist on vision core must include view_image: {tools:?}"
                    );
                    let (eround, id) = {
                        let mut st = state.lock().unwrap();
                        let r = st.explore_round;
                        st.explore_round += 1;
                        if r == 1 {
                            st.worker_saw_explore_images = imgs;
                        }
                        (r, st.store.put("exp"))
                    };
                    if eround == 0 {
                        send_tool_call_turn(
                            &tx,
                            &id,
                            vec![(
                                0,
                                "vi-exp",
                                "view_image",
                                json!({"path": "before.png"}).to_string(),
                            )],
                            100,
                        );
                    } else {
                        send_finish_turn(
                            &tx,
                            &id,
                            json!({
                                "success": true,
                                "summary": "before.png shows misaligned header.",
                                "pins": [],
                                "image_pins": [
                                    {"path": "before.png", "note": "header overlap"}
                                ]
                            }),
                            125,
                        );
                    }
                } else {
                    assert!(
                        !tools.contains(&"view_image"),
                        "main trunk stays pure orchestrator without raw view_image: {tools:?}"
                    );
                    let (tround, id) = {
                        let mut st = state.lock().unwrap();
                        let r = st.trunk_round;
                        st.trunk_round += 1;
                        if r == 1 {
                            st.trunk_saw_explore_pin_images = imgs;
                        } else if r == 2 {
                            st.trunk_saw_modify_pin_images = imgs;
                        }
                        (r, st.store.put("trunk"))
                    };
                    if tround == 0 {
                        send_tool_call_turn(
                            &tx,
                            &id,
                            vec![(
                                0,
                                "call-exp",
                                "scout",
                                json!({"question": "Inspect before.png"}).to_string(),
                            )],
                            90,
                        );
                    } else if tround == 1 {
                        send_tool_call_turn(
                            &tx,
                            &id,
                            vec![(
                                0,
                                "call-mod",
                                "modify",
                                json!({"task": "Render updated after.png"}).to_string(),
                            )],
                            140,
                        );
                    } else {
                        send_text_turn(&tx, &id, "Inspected both before.png and after.png.", 200);
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());
    fs::write(repo.path().join("before.png"), tiny_png(5, 6)).unwrap();

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(64),
        trunk_round: 0,
        explore_round: 0,
        modify_round: 0,
        worker_saw_explore_images: Vec::new(),
        worker_saw_modify_overlay_images: Vec::new(),
        trunk_saw_explore_pin_images: Vec::new(),
        trunk_saw_modify_pin_images: Vec::new(),
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    let res = session
        .run_turn(
            "Check before.png and render after.png",
            AnswerFormat::None,
            cancel_rx,
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .unwrap();

    assert_eq!(res.text, "Inspected both before.png and after.png.");
    assert!(repo.path().join("after.png").exists(), "modify must commit after.png");

    let st = state.lock().unwrap();
    assert_eq!(st.worker_saw_explore_images.len(), 1);
    assert!(st.worker_saw_explore_images[0].starts_with("data:image/png;base64,"));
    assert_eq!(st.trunk_saw_explore_pin_images, st.worker_saw_explore_images);

    assert_eq!(st.worker_saw_modify_overlay_images.len(), 1);
    assert!(st.worker_saw_modify_overlay_images[0].starts_with("data:image/png;base64,"));
    assert_eq!(
        st.trunk_saw_modify_pin_images,
        st.worker_saw_modify_overlay_images,
        "after.png hydrated from disk post-merge must match what modify viewed in overlay"
    );

    // Persisted session transcript must retain hydrated image_urls for clean continuation rebuilds.
    let stored_tool_images: usize = session
        .session_record()
        .transcript_fallback
        .iter()
        .filter(|m| m.role == "tool")
        .map(|m| m.image_urls.len())
        .sum();
    assert_eq!(stored_tool_images, 2);

    server_task.abort();
}

#[tokio::test]
async fn vision_probe_receives_vision_scout_prompt_and_hydrates_image_pins() {
    fn tiny_png(w: u32, h: u32) -> Vec<u8> {
        let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        out.extend_from_slice(&13u32.to_be_bytes());
        out.extend_from_slice(b"IHDR");
        out.extend_from_slice(&w.to_be_bytes());
        out.extend_from_slice(&h.to_be_bytes());
        out.extend_from_slice(&[8, 2, 0, 0, 0]);
        out.extend_from_slice(&0u32.to_be_bytes());
        out
    }

    struct State {
        store: BoundedMockStore,
        probe_round: usize,
        saw_probe_prompt: Option<String>,
        saw_probe_images: Vec<String>,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-vlm".into(),
                max_model_len: 32_768,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                tool_parser_kind: "dsml".into(),
                supports_vision: true,
                max_image_bytes: 4 * 1024 * 1024,
                max_images_per_prompt: 16,
                ..Default::default()
            }))
        }
        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 80)))
        }
        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if st.store.get(&id) {
                Ok(Response::new(cont_info(&id, "", 80)))
            } else {
                Err(Status::not_found("missing"))
            }
        }
        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let mut st = self.0.lock().unwrap();
            Ok(Response::new(DeleteContinuationResponse {
                deleted: st.store.delete(&req.into_inner().continuation_id),
                ..Default::default()
            }))
        }
        async fn append(
            &self,
            req: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            let mut stream = req.into_inner();
            while let Some(Ok(_)) = stream.next().await {}
            let id = self.0.lock().unwrap().store.put("append");
            Ok(Response::new(AppendResponse {
                continuation: Some(cont_info(&id, "", 100)),
                prompt_tokens: 100,
                reused_tokens: 80,
                elapsed_ms: 2,
            }))
        }
        type SessionStream = ServerStream;
        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(16);
            tokio::spawn(async move {
                let first = match inbound.message().await {
                    Ok(Some(ev)) => ev,
                    _ => return,
                };
                let Some(session_client_event::Event::Start(start)) = first.event else {
                    return;
                };
                let tools = allowed_tools(&start);
                assert!(
                    tools.contains(&"view_image"),
                    "/probe on vision core must allow view_image: {tools:?}"
                );
                let (round, id) = {
                    let mut st = state.lock().unwrap();
                    let r = st.probe_round;
                    st.probe_round += 1;
                    if r == 0 {
                        let prompt = start
                            .delta_messages
                            .iter()
                            .filter(|m| m.role == Role::User as i32)
                            .flat_map(|m| m.parts.iter())
                            .filter_map(|p| match &p.part {
                                Some(message_part::Part::Text(t)) => Some(t.as_str()),
                                _ => None,
                            })
                            .collect::<Vec<_>>()
                            .join("\n");
                        st.saw_probe_prompt = Some(prompt);
                    } else if r == 1 {
                        for msg in &start.delta_messages {
                            for part in &msg.parts {
                                if let Some(message_part::Part::ToolResult(tr)) = &part.part {
                                    st.saw_probe_images.extend(tr.image_urls.iter().cloned());
                                }
                            }
                        }
                    }
                    (r, st.store.put("probe"))
                };
                if round == 0 {
                    send_tool_call_turn(
                        &tx,
                        &id,
                        vec![(
                            0,
                            "vi-probe",
                            "view_image",
                            json!({"path": "shot.png"}).to_string(),
                        )],
                        95,
                    );
                } else {
                    send_finish_turn(
                        &tx,
                        &id,
                        json!({
                            "success": true,
                            "summary": "Inspected shot.png via /probe.",
                            "pins": [],
                            "image_pins": [
                                {"path": "shot.png", "note": "probe screenshot"}
                            ]
                        }),
                        120,
                    );
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());
    fs::write(repo.path().join("shot.png"), tiny_png(4, 4)).unwrap();

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(32),
        probe_round: 0,
        saw_probe_prompt: None,
        saw_probe_images: Vec::new(),
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    let probe = session
        .run_probe("Inspect shot.png", cancel_rx, &AutoAllowApproval)
        .await
        .unwrap();

    assert!(probe.success);
    assert_eq!(probe.image_pins.len(), 1);
    assert_eq!(probe.image_pins[0].path, "shot.png");
    assert!(probe.image_pins[0].data_url.starts_with("data:image/png;base64,"));

    let st = state.lock().unwrap();
    let prompt = st
        .saw_probe_prompt
        .as_deref()
        .expect("probe must send a Role::User scout prompt");
    assert!(
        prompt.contains("`view_image`") && prompt.contains("image_pins"),
        "/probe on vision core must receive vision scout prompt, got: {prompt}"
    );
    assert_eq!(st.saw_probe_images.len(), 1);
    assert_eq!(st.saw_probe_images[0], probe.image_pins[0].data_url);

    server_task.abort();
}

#[tokio::test]
async fn single_modify_persists_full_worktree_on_success_and_rolls_back_on_failure() {
    struct State {
        store: BoundedMockStore,
        trunk_round: usize,
        worker_calls: usize,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.get(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.delete(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(DeleteContinuationResponse { deleted: true, ..Default::default() }))
        }

        async fn append(
            &self,
            req: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            let mut stream = req.into_inner();
            while let Some(Ok(_)) = stream.next().await {}
            let mut st = self.0.lock().unwrap();
            let id = st.store.put("app");
            Ok(Response::new(AppendResponse {
                continuation: Some(cont_info(&id, "", 130)),
                prompt_tokens: 130,
                reused_tokens: 120,
                elapsed_ms: 1,
            }))
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    let tools = allowed_tools(&start);
                    let delta = extract_delta_text(&start);
                    let parent = start.parent_continuation_id.clone();

                    let mut st = state.lock().unwrap();
                    if !st.store.get(&parent) {
                        send_session_error(&tx, "not_found", "missing parent".to_owned());
                        continue;
                    }

                    if tools.contains(&"modify") {
                        let round = st.trunk_round;
                        st.trunk_round += 1;
                        if round == 0 {
                            // First modify writes ignored outputs + `.git/` then fails (`success: false`).
                            let id = st.store.put("t-fail-attempt");
                            drop(st);
                            send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "m-fail",
                                    "modify",
                                    json!({"task": "Attempt failing build"}).to_string(),
                                )],
                                120,
                            );
                        } else if round == 1 {
                            assert!(
                                delta.contains("0 file changes were applied"),
                                "expected atomic rollback notice in trunk delta: {delta}"
                            );
                            // Second modify writes ignored build artifact + `.git/` commit and succeeds.
                            let id = st.store.put("t-ok");
                            drop(st);
                            send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "m-ok",
                                    "modify",
                                    json!({"task": "Build dist bundle and commit"}).to_string(),
                                )],
                                140,
                            );
                        } else {
                            assert!(
                                delta.contains("Persisted `.git/` metadata changes"),
                                "expected .git persistence notice in trunk delta: {delta}"
                            );
                            let id = st.store.put("t-done");
                            drop(st);
                            send_text_turn(&tx, &id, "Built dist/bundle.js and committed.", 160);
                        }
                    } else {
                        let step = st.worker_calls;
                        st.worker_calls += 1;
                        let id = st.store.put("w");
                        drop(st);
                        match step {
                            0 => {
                                send_tool_call_turn(
                                    &tx,
                                    &id,
                                    vec![(
                                        0,
                                        "sh-fail",
                                        "shell",
                                        json!({
                                            "command": "mkdir -p dist && echo 'bad' > dist/failed.js && echo 'bad' > leaked.txt && git add leaked.txt && git commit -q -m 'should roll back'",
                                            "cwd": ".",
                                            "timeout_seconds": 15
                                        })
                                        .to_string(),
                                    )],
                                    130,
                                );
                            }
                            1 => {
                                send_finish_turn(
                                    &tx,
                                    &id,
                                    json!({
                                        "success": false,
                                        "summary": "Build failed; aborting without persisting.",
                                        "pins": []
                                    }),
                                    135,
                                );
                            }
                            2 => {
                                send_tool_call_turn(
                                    &tx,
                                    &id,
                                    vec![(
                                        0,
                                        "sh-ok",
                                        "shell",
                                        json!({
                                            "command": "mkdir -p dist && echo 'built' > dist/bundle.js && echo 'ok' > ok.txt && git add ok.txt && git commit -q -m 'built bundle'",
                                            "cwd": ".",
                                            "timeout_seconds": 15
                                        })
                                        .to_string(),
                                    )],
                                    150,
                                );
                            }
                            _ => {
                                send_finish_turn(
                                    &tx,
                                    &id,
                                    json!({
                                        "success": true,
                                        "summary": "Built dist/bundle.js and committed ok.txt",
                                        "pins": []
                                    }),
                                    155,
                                );
                            }
                        }
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());
    fs::write(repo.path().join(".gitignore"), "dist/\n").unwrap();

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(32),
        trunk_round: 0,
        worker_calls: 0,
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    let res = session
        .run_turn(
            "Build bundle",
            AnswerFormat::None,
            cancel_rx,
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .unwrap();

    assert_eq!(res.text, "Built dist/bundle.js and committed.");
    // Failed first modify must have rolled back atomically (no ignored file, no source file, no commit).
    assert!(!repo.path().join("dist/failed.js").exists());
    assert!(!repo.path().join("leaked.txt").exists());
    // Accepted second modify persisted ignored build output, tracked file, and `.git/` commit.
    assert_eq!(
        fs::read_to_string(repo.path().join("dist/bundle.js")).unwrap(),
        "built\n"
    );
    assert_eq!(
        fs::read_to_string(repo.path().join("ok.txt")).unwrap(),
        "ok\n"
    );
    let log_out = std::process::Command::new("git")
        .args(["log", "--pretty=%s"])
        .current_dir(repo.path())
        .output()
        .unwrap();
    assert!(log_out.status.success());
    let log_str = String::from_utf8_lossy(&log_out.stdout);
    assert!(
        log_str.contains("built bundle") && !log_str.contains("should roll back"),
        "expected only accepted commit in host git log: {log_str}"
    );

    server_task.abort();
}

#[tokio::test]
async fn resume_rebuilds_live_continuation_when_prefix_fingerprint_is_missing_or_stale() {
    struct State {
        store: BoundedMockStore,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("rebuilt");
            Ok(Response::new(cont_info(&id, "", 120)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.get(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.delete(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(DeleteContinuationResponse { deleted: true, ..Default::default() }))
        }

        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unreachable!()
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            _: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            unreachable!()
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    // Pre-seed a LIVE continuation on the server representing a pre-upgrade session with no
    // `prefix_fingerprint` saved on disk.
    let mut mock_store = BoundedMockStore::new(16);
    let legacy_cont_id = mock_store.put("legacy-live");
    let legacy_cp_cont_id = mock_store.put("legacy-cp-live");
    let store = SessionStore::with_base_dir(store_dir.path().to_path_buf(), repo.path());
    store
        .save_session(&SessionRecord {
            session_id: "s-legacy".into(),
            continuation_id: legacy_cont_id.clone(),
            git_tree_oid: None,
            model_id: "mock-model".into(),
            prefix_fingerprint: None,
            created_unix_ms: 1000,
            updated_unix_ms: 1000,
            title: "Legacy session".into(),
            transcript_fallback: vec![StoredMessage {
                role: "user".into(),
                text: "Old turn".into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                tool_name: None,
                is_error: false,
                image_urls: Vec::new(),
            }],
            checkpoints: vec![TurnCheckpoint {
                turn_index: 1,
                continuation_id: legacy_cp_cont_id.clone(),
                git_tree_oid: None,
                summary: "old cp".into(),
                created_unix_ms: 1000,
                transcript_len: 0,
                prefix_fingerprint: None,
            }],
            pending_rewind: None,
        })
        .unwrap();

    let state = Arc::new(Mutex::new(State { store: mock_store }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.resume_session_id = Some("s-legacy".into());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg.clone(), client.clone())
        .await
        .unwrap();
    assert_ne!(
        session.session_record().continuation_id,
        legacy_cont_id,
        "resuming a session with a missing/stale prefix_fingerprint must rebuild instead of reusing a stale server continuation"
    );
    assert!(session.session_record().prefix_fingerprint.is_some());
    {
        let st = state.lock().unwrap();
        assert_eq!(st.store.created_requests.len(), 1);
        let modify_tool = st.store.created_requests[0]
            .tools
            .iter()
            .find(|t| t.name == "modify")
            .expect("modify tool in rebuilt continuation");
        assert!(
            modify_tool.parameters_json.contains("\"task\"")
                && !modify_tool.parameters_json.contains("\"persist_all\""),
            "rebuilt continuation must carry the current modify schema"
        );
        assert!(
            st.store.deleted_ids.contains(&legacy_cont_id),
            "stale server continuation should be deleted best-effort after rebuild"
        );
    }

    // Rewinding to a checkpoint captured before the catalog upgrade must rebuild instead of
    // reusing its live old-schema continuation ID.
    session.rewind(Some(1)).await.unwrap();
    assert_ne!(
        session.session_record().continuation_id,
        legacy_cp_cont_id,
        "rewinding to a checkpoint with no matching prefix_fingerprint must rebuild"
    );
    assert_eq!(state.lock().unwrap().store.created_requests.len(), 2);

    // Resuming a second time with the matching fingerprint must reuse the live continuation with
    // zero extra CreateContinuation calls.
    let second_id = session.session_record().continuation_id.clone();
    let resumed_again = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap();
    assert_eq!(resumed_again.session_record().continuation_id, second_id);
    assert_eq!(state.lock().unwrap().store.created_requests.len(), 2);

    server_task.abort();
}

#[tokio::test]
async fn deferred_resume_reads_the_stored_record_before_resolving_the_continuation() {
    struct State {
        store: BoundedMockStore,
        get_continuation_calls: usize,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("rebuilt");
            Ok(Response::new(cont_info(&id, "", 120)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            st.get_continuation_calls += 1;
            if !st.store.get(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.delete(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(DeleteContinuationResponse {
                deleted: true,
                ..Default::default()
            }))
        }

        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unreachable!()
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            _: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            unreachable!()
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let store = SessionStore::with_base_dir(store_dir.path().to_path_buf(), repo.path());
    store
        .save_session(&SessionRecord {
            session_id: "s-stored".into(),
            continuation_id: "stored-continuation".into(),
            git_tree_oid: None,
            model_id: "mock-model".into(),
            prefix_fingerprint: None,
            created_unix_ms: 1000,
            updated_unix_ms: 2000,
            title: "Stored session".into(),
            transcript_fallback: vec![StoredMessage {
                role: "user".into(),
                text: "Earlier question".into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                tool_name: None,
                is_error: false,
                image_urls: Vec::new(),
            }],
            checkpoints: Vec::new(),
            pending_rewind: None,
        })
        .unwrap();

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(16),
        get_continuation_calls: 0,
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.resume_session_id = Some("s-stored".into());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client_deferred(cfg, client)
        .await
        .unwrap();

    // The stored record is current and on screen; nothing about its continuation has reached the
    // server yet.
    assert_eq!(session.session_id(), "s-stored");
    assert_eq!(session.session_record().title, "Stored session");
    assert_eq!(session.session_record().transcript_fallback.len(), 1);
    assert_eq!(
        session.session_record().continuation_id,
        "stored-continuation"
    );
    assert!(session.continuation_pending());
    {
        let st = state.lock().unwrap();
        assert_eq!(
            st.get_continuation_calls, 0,
            "connecting with a deferred resume must not look the continuation up"
        );
        assert!(st.store.created_requests.is_empty());
    }

    // No turn can run on the unresolved continuation.
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    let err = session
        .run_turn(
            "Carry on",
            AnswerFormat::None,
            cancel_rx,
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .expect_err("a turn must not run before the continuation is resolved");
    assert!(
        matches!(&err, HarnessError::Session { code, .. } if code == "CONTINUATION_PENDING"),
        "unexpected error: {err}"
    );
    let (_btw_cancel_tx, btw_cancel_rx) = watch::channel(false);
    let btw_err = session
        .btw_handle()
        .run_btw(
            "What is here?",
            btw_cancel_rx,
            None,
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .expect_err("/btw must not fork off an unresolved continuation");
    assert!(
        matches!(&btw_err, HarnessError::Session { code, .. } if code == "CONTINUATION_PENDING"),
        "unexpected /btw error: {btw_err}"
    );

    // Resolving the continuation rebuilds it from the stored transcript and makes the session
    // usable.
    session.attach_continuation().await.unwrap();
    assert!(!session.continuation_pending());
    assert_ne!(session.continuation_id(), "stored-continuation");
    assert_eq!(state.lock().unwrap().store.created_requests.len(), 1);

    // A second resolve is a no-op.
    session.attach_continuation().await.unwrap();
    assert_eq!(state.lock().unwrap().store.created_requests.len(), 1);

    server_task.abort();
}

#[tokio::test]
async fn attach_continuation_stays_pending_when_the_rebuild_fails_and_resolves_on_retry() {
    struct State {
        store: BoundedMockStore,
        fail_create: bool,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            if st.fail_create {
                return Err(Status::unavailable("prefill failed"));
            }
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("rebuilt");
            Ok(Response::new(cont_info(&id, "", 120)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.get(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn delete_continuation(
            &self,
            _: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            Ok(Response::new(DeleteContinuationResponse {
                deleted: true,
                ..Default::default()
            }))
        }

        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unreachable!()
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            _: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            unreachable!()
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());
    let store = SessionStore::with_base_dir(store_dir.path().to_path_buf(), repo.path());
    store
        .save_session(&SessionRecord {
            session_id: "s-stored".into(),
            continuation_id: "stored-continuation".into(),
            git_tree_oid: None,
            model_id: "mock-model".into(),
            prefix_fingerprint: None,
            created_unix_ms: 1000,
            updated_unix_ms: 2000,
            title: "Stored session".into(),
            transcript_fallback: vec![StoredMessage {
                role: "user".into(),
                text: "Earlier question".into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                tool_name: None,
                is_error: false,
                image_urls: Vec::new(),
            }],
            checkpoints: Vec::new(),
            pending_rewind: None,
        })
        .unwrap();

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(16),
        fail_create: true,
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.resume_session_id = Some("s-stored".into());

    let mut session = AgentSession::connect_with_client_deferred(cfg, client)
        .await
        .unwrap();
    assert!(session.continuation_pending());

    // A failed rebuild leaves the stored continuation in place and the session unresolved, so a
    // later attempt retries instead of running against a continuation the server never confirmed.
    session.attach_continuation().await.unwrap_err();
    assert!(session.continuation_pending());
    assert_eq!(
        session.session_record().continuation_id,
        "stored-continuation"
    );
    assert!(state.lock().unwrap().store.created_requests.is_empty());

    state.lock().unwrap().fail_create = false;
    session.attach_continuation().await.unwrap();
    assert!(!session.continuation_pending());
    assert_ne!(
        session.session_record().continuation_id,
        "stored-continuation"
    );
    assert_eq!(state.lock().unwrap().store.created_requests.len(), 1);

    server_task.abort();
}

#[tokio::test]
async fn second_loop_break_truncates_prior_recovery_and_preserves_kept_reasoning() {
    #[derive(Default)]
    struct State {
        next_id: AtomicUsize,
        turns: Vec<StartTurn>,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 1000,
                max_concurrency: 4,
                strict_tools: false,
                ..Default::default()
            }))
        }
        async fn create_continuation(
            &self,
            _: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let seq = self.0.lock().unwrap().next_id.fetch_add(1, AtomicOrdering::Relaxed);
            Ok(Response::new(cont_info(&format!("loop2-root-{seq}"), "", 100)))
        }
        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            Ok(Response::new(cont_info(
                &req.into_inner().continuation_id,
                "",
                100,
            )))
        }
        async fn delete_continuation(
            &self,
            _: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            Ok(Response::new(DeleteContinuationResponse { deleted: true, ..Default::default() }))
        }
        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }
        type SessionStream = ServerStream;
        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(64);
            tokio::spawn(async move {
                while let Some(Ok(ev)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = ev.event else {
                        continue;
                    };
                    let idx = {
                        let mut st = state.lock().unwrap();
                        let idx = st.turns.len();
                        st.turns.push(start.clone());
                        idx
                    };
                    let cont_id = format!("loop2-c-{idx}");
                    if idx == 0 {
                        // First attempt loops in reasoning with enough clean reasoning to trigger
                        // continue_final_message="content".
                        let _ = tx.try_send(Ok(SessionServerEvent {
                            sequence: 1,
                            event: Some(session_server_event::Event::Started(TurnStarted {
                                turn_id: "t0".into(),
                                prompt_tokens: 100,
                                reused_tokens: 50,
                                speculative_grammar_active: true,
                                parent_prefix_tokens: 50,
                            })),
                        }));
                        let _ = tx.try_send(Ok(SessionServerEvent {
                            sequence: 2,
                            event: Some(session_server_event::Event::ReasoningDelta(
                                ReasoningDelta {
                                    text: "First attempt analyzed the parser invariants carefully before looping. ".into(),
                                },
                            )),
                        }));
                        let rep = "Wait let me double check the exact same field name over again!! ";
                        for i in 0..5u64 {
                            let _ = tx.try_send(Ok(SessionServerEvent {
                                sequence: 3 + i,
                                event: Some(session_server_event::Event::ReasoningDelta(
                                    ReasoningDelta { text: rep.into() },
                                )),
                            }));
                        }
                        tokio::time::sleep(Duration::from_secs(2)).await;
                    } else if idx == 1 {
                        // Second attempt loops immediately in text (zero clean reasoning) ->
                        // must truncate break #1's Assistant(Reasoning) before pushing break #2's
                        // User nudge.
                        let _ = tx.try_send(Ok(SessionServerEvent {
                            sequence: 1,
                            event: Some(session_server_event::Event::Started(TurnStarted {
                                turn_id: "t1".into(),
                                prompt_tokens: 120,
                                reused_tokens: 50,
                                speculative_grammar_active: true,
                                parent_prefix_tokens: 50,
                            })),
                        }));
                        let rep = "Repeating the exact same sentence over and over without progress. ";
                        for i in 0..5u64 {
                            let _ = tx.try_send(Ok(SessionServerEvent {
                                sequence: 2 + i,
                                event: Some(session_server_event::Event::TextDelta(TextDelta {
                                    text: rep.into(),
                                })),
                            }));
                        }
                        tokio::time::sleep(Duration::from_secs(2)).await;
                    } else {
                        send_text_turn(&tx, &cont_id, "Final concise answer.", 130);
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());
    let state = Arc::new(Mutex::new(State::default()));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;
    let mut session = AgentSession::connect_with_client(cfg, client).await.unwrap();
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    let result = session
        .run_turn(
            "Diagnose parser",
            AnswerFormat::None,
            cancel_rx,
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .unwrap();
    assert_eq!(result.text, "Final concise answer.");

    let st = state.lock().unwrap();
    assert_eq!(st.turns.len(), 3);
    // Attempt 2 (break #1): [User("Diagnose parser"), Assistant(Reasoning)] with continue_final_message="content".
    assert_eq!(st.turns[1].continue_final_message, "content");
    assert_eq!(st.turns[1].delta_messages.len(), 2);
    assert_eq!(st.turns[1].delta_messages[1].role, Role::Assistant as i32);
    // Attempt 3 (break #2): must truncate break #1's Assistant(Reasoning) before pushing User nudge,
    // leaving [User("Diagnose parser"), User("You entered a repetition loop...")] with no stacked Assistant.
    assert!(st.turns[2].continue_final_message.is_empty());
    assert_eq!(st.turns[2].delta_messages.len(), 2);
    assert!(
        st.turns[2]
            .delta_messages
            .iter()
            .all(|m| m.role == Role::User as i32),
        "second loop break must not retain break #1's partial assistant message: {:?}",
        st.turns[2].delta_messages
    );

    server_task.abort();
}

#[tokio::test]
async fn reasoning_effort_flag_reaches_start_turn_and_rejects_undeclared_levels() {
    #[derive(Default)]
    struct State {
        created: Vec<CreateContinuationRequest>,
        starts: Vec<StartTurn>,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-effort".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                reasoning_efforts: vec!["low".into(), "high".into(), "max".into()],
                default_reasoning_effort: "high".into(),
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            self.0.lock().unwrap().created.push(req.into_inner());
            Ok(Response::new(cont_info("root", "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            Ok(Response::new(cont_info(
                &req.into_inner().continuation_id,
                "",
                100,
            )))
        }

        async fn delete_continuation(
            &self,
            _: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            Ok(Response::new(DeleteContinuationResponse { deleted: true, ..Default::default() }))
        }

        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unreachable!()
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    state.lock().unwrap().starts.push(start);
                    send_text_turn(&tx, "turn-done", "Effort recorded.", 120);
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());
    let state = Arc::new(Mutex::new(State::default()));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let config = |effort: Option<&str>| {
        let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
        cfg.session_store_dir = Some(store_dir.path().to_path_buf());
        cfg.allow_unsafe = true;
        cfg.reasoning_effort = effort.map(str::to_owned);
        cfg
    };

    let mut session = AgentSession::connect_with_client(config(Some("max")), client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    session
        .run_turn(
            "Record the requested effort",
            AnswerFormat::None,
            cancel_rx,
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .unwrap();
    assert_eq!(
        state.lock().unwrap().created[0].reasoning_effort.as_deref(),
        Some("max")
    );
    assert_eq!(
        state.lock().unwrap().starts[0].reasoning_effort.as_deref(),
        Some("max")
    );

    // A level the server does not declare fails before any continuation is created.
    let (_addr, client, _server_task) = spawn_mock_service(MockSvc(state.clone())).await;
    let err = AgentSession::connect_with_client(config(Some("turbo")), client)
        .await
        .err()
        .expect("an undeclared effort must fail to connect");
    assert!(
        err.to_string()
            .contains("server levels: low, high, max"),
        "unexpected error: {err}"
    );

    // Without the flag no effort is sent, leaving the server default in force.
    let (_addr, client, _server_task) = spawn_mock_service(MockSvc(state.clone())).await;
    let mut session = AgentSession::connect_with_client(config(None), client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    session
        .run_turn(
            "Use the server default",
            AnswerFormat::None,
            cancel_rx,
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .unwrap();
    assert_eq!(
        state.lock().unwrap().starts[1].reasoning_effort.as_deref(),
        None
    );

    // `/effort` changes the level for later turns of the connected session.
    session.set_reasoning_effort(Some("low".into()));
    assert_eq!(session.reasoning_effort(), Some("low"));
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    session
        .run_turn(
            "Record the updated effort",
            AnswerFormat::None,
            cancel_rx,
            |_| {},
            &AutoAllowApproval,
        )
        .await
        .unwrap();
    assert_eq!(
        state.lock().unwrap().starts[2].reasoning_effort.as_deref(),
        Some("low")
    );

    server_task.abort();
}

#[tokio::test]
async fn steer_esc_first_press_interrupts_worker_tool_preserves_overlay_and_second_press_terminates_worker_to_trunk() {
    struct State {
        store: BoundedMockStore,
        trunk_round: usize,
        worker_round: usize,
        saw_interrupted_tool_and_steer: bool,
        saw_trunk_worker_termination: bool,
    }
    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.get(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.delete(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(DeleteContinuationResponse { deleted: true, ..Default::default() }))
        }

        async fn append(
            &self,
            req: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            let mut stream = req.into_inner();
            while let Some(Ok(_)) = stream.next().await {}
            let mut st = self.0.lock().unwrap();
            let id = st.store.put("app");
            Ok(Response::new(AppendResponse {
                continuation: Some(cont_info(&id, "", 130)),
                prompt_tokens: 130,
                reused_tokens: 120,
                elapsed_ms: 1,
            }))
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    let tools = allowed_tools(&start);
                    let delta = extract_delta_text(&start);
                    let parent = start.parent_continuation_id.clone();

                    let mut st = state.lock().unwrap();
                    if !st.store.get(&parent) {
                        send_session_error(&tx, "not_found", "missing parent".to_owned());
                        continue;
                    }

                    if tools.contains(&"modify") {
                        let round = st.trunk_round;
                        st.trunk_round += 1;
                        match round {
                            0 => {
                                let id = st.store.put("t-1");
                                drop(st);
                                send_tool_call_turn(
                                    &tx,
                                    &id,
                                    vec![(
                                        0,
                                        "m-1",
                                        "modify",
                                        json!({"task": "Run checks and write output"}).to_string(),
                                    )],
                                    120,
                                );
                            }
                            1 => {
                                let id = st.store.put("t-1-done");
                                drop(st);
                                send_text_turn(&tx, &id, "Phase 1 complete.", 140);
                            }
                            2 => {
                                let id = st.store.put("t-2");
                                drop(st);
                                send_tool_call_turn(
                                    &tx,
                                    &id,
                                    vec![(
                                        0,
                                        "m-2",
                                        "modify",
                                        json!({"task": "Run long task"}).to_string(),
                                    )],
                                    150,
                                );
                            }
                            _ => {
                                assert!(
                                    delta.contains("Worker terminated by user before completion")
                                        && delta.contains("Actually do not edit anything"),
                                    "trunk must receive worker termination notice and steer: {delta}"
                                );
                                st.saw_trunk_worker_termination = true;
                                let id = st.store.put("t-2-done");
                                drop(st);
                                send_text_turn(
                                    &tx,
                                    &id,
                                    "Understood, stopped worker and left repo untouched.",
                                    170,
                                );
                            }
                        }
                    } else {
                        let step = st.worker_round;
                        st.worker_round += 1;
                        let id = st.store.put("w");
                        match step {
                            0 => {
                                // Phase 1 worker: write a file in overlay, then start a slow shell
                                // that will be interrupted by 1st Esc.
                                drop(st);
                                send_tool_call_turn(
                                    &tx,
                                    &id,
                                    vec![
                                        (
                                            0,
                                            "w-keep",
                                            "write",
                                            json!({
                                                "path": "kept_before_interrupt.txt",
                                                "content": "before\n"
                                            })
                                            .to_string(),
                                        ),
                                        (
                                            1,
                                            "sh-interrupt",
                                            "shell",
                                            json!({
                                                "command": "echo partial-out && sleep 30",
                                                "cwd": ".",
                                                "timeout_seconds": 30
                                            })
                                            .to_string(),
                                        ),
                                    ],
                                    130,
                                );
                            }
                            1 => {
                                // Must receive failed interrupted shell result + pending steer.
                                assert!(
                                    delta.contains("interrupted by user steering")
                                        && delta.contains("partial-out")
                                        && delta.contains("Stop waiting and write steered.txt"),
                                    "worker must receive interrupted tool result and injected steer: {delta}"
                                );
                                st.saw_interrupted_tool_and_steer = true;
                                drop(st);
                                send_tool_call_turn(
                                    &tx,
                                    &id,
                                    vec![(
                                        0,
                                        "w-steered",
                                        "write",
                                        json!({
                                            "path": "steered.txt",
                                            "content": "after-steer\n"
                                        })
                                        .to_string(),
                                    )],
                                    135,
                                );
                            }
                            2 => {
                                drop(st);
                                send_finish_turn(
                                    &tx,
                                    &id,
                                    json!({
                                        "success": true,
                                        "summary": "Handled steer after tool interrupt.",
                                        "pins": []
                                    }),
                                    138,
                                );
                            }
                            _ => {
                                // Phase 2 worker: write an overlay file, then block in shell until
                                // 2nd Esc terminates the worker.
                                drop(st);
                                send_tool_call_turn(
                                    &tx,
                                    &id,
                                    vec![
                                        (
                                            0,
                                            "w-rollback",
                                            "write",
                                            json!({
                                                "path": "rolled_back.txt",
                                                "content": "should-not-land\n"
                                            })
                                            .to_string(),
                                        ),
                                        (
                                            1,
                                            "sh-terminate",
                                            "shell",
                                            json!({
                                                "command": "sleep 30",
                                                "cwd": ".",
                                                "timeout_seconds": 30
                                            })
                                            .to_string(),
                                        ),
                                    ],
                                    155,
                                );
                            }
                        }
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(32),
        trunk_round: 0,
        worker_round: 0,
        saw_interrupted_tool_and_steer: false,
        saw_trunk_worker_termination: false,
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));

    // Phase 1: 1st Esc interrupts the running shell tool inside the worker, injects the pending
    // steer, preserves the CoW overlay, and lets the worker finish cleanly.
    let (_cancel_tx1, cancel_rx1) = watch::channel(false);
    let steer1 = SteerChannel::new();
    let steer1_cb = steer1.clone();
    let mut saw_worker_steered = false;
    let mut saw_interrupted_card = false;
    let started1 = std::time::Instant::now();
    let res1 = session
        .run_turn_steerable(
            "Do phase 1",
            AnswerFormat::None,
            cancel_rx1,
            Some(steer1),
            |ev| match ev {
                AgentEvent::WorkerToolCall { call_id, .. } if call_id == "sh-interrupt" => {
                    let s = steer1_cb.clone();
                    tokio::spawn(async move {
                        tokio::time::sleep(std::time::Duration::from_millis(120)).await;
                        s.push("Stop waiting and write steered.txt".into());
                        s.interrupt_active_tools();
                    });
                }
                AgentEvent::WorkerToolResult { card, .. } if card.call_id == "sh-interrupt" => {
                    assert!(card.is_error);
                    assert!(
                        card.summary.contains("interrupted by user steer"),
                        "unexpected summary: {}",
                        card.summary
                    );
                    saw_interrupted_card = true;
                }
                AgentEvent::WorkerSteered { .. } => {
                    saw_worker_steered = true;
                }
                _ => {}
            },
            &AutoAllowApproval,
        )
        .await
        .unwrap();
    assert!(
        started1.elapsed() < std::time::Duration::from_secs(10),
        "1st Esc must interrupt sleep 30 promptly"
    );
    assert!(!res1.cancelled);
    assert_eq!(res1.text, "Phase 1 complete.");
    assert!(saw_interrupted_card);
    assert!(saw_worker_steered);
    assert!(state.lock().unwrap().saw_interrupted_tool_and_steer);
    // Both pre-interrupt and post-steer writes in the worker's CoW overlay must have persisted.
    assert_eq!(
        fs::read_to_string(repo.path().join("kept_before_interrupt.txt")).unwrap(),
        "before\n"
    );
    assert_eq!(
        fs::read_to_string(repo.path().join("steered.txt")).unwrap(),
        "after-steer\n"
    );

    // Phase 2: 2nd Esc terminates the worker, rolls back its uncommitted CoW overlay atomically,
    // and notifies the main thread without aborting the turn.
    let (_cancel_tx2, cancel_rx2) = watch::channel(false);
    let steer2 = SteerChannel::new();
    let steer2_cb = steer2.clone();
    let started2 = std::time::Instant::now();
    let res2 = session
        .run_turn_steerable(
            "Do phase 2",
            AnswerFormat::None,
            cancel_rx2,
            Some(steer2),
            |ev| {
                if let AgentEvent::WorkerToolCall { call_id, .. } = ev
                    && call_id == "sh-terminate"
                {
                    let s = steer2_cb.clone();
                    tokio::spawn(async move {
                        tokio::time::sleep(std::time::Duration::from_millis(120)).await;
                        s.push("Actually do not edit anything".into());
                        s.terminate_active_workers();
                    });
                }
            },
            &AutoAllowApproval,
        )
        .await
        .unwrap();
    assert!(
        started2.elapsed() < std::time::Duration::from_secs(10),
        "2nd Esc must terminate sleep 30 promptly"
    );
    assert!(
        !res2.cancelled,
        "2nd Esc must notify the main thread rather than aborting the whole turn"
    );
    assert_eq!(
        res2.text,
        "Understood, stopped worker and left repo untouched."
    );
    assert!(state.lock().unwrap().saw_trunk_worker_termination);
    assert!(
        !repo.path().join("rolled_back.txt").exists(),
        "terminated worker overlay must roll back atomically"
    );

    server_task.abort();
}

#[tokio::test]
async fn parallel_batch_esc_interrupts_blocked_shell_worker_after_fast_sibling_consumes_steer() {
    struct State {
        store: BoundedMockStore,
        trunk_round: usize,
        slow_worker_round: usize,
        fast_worker_round: usize,
        saw_slow_worker_interrupted_and_steered: bool,
        saw_fast_worker_shell_succeeded: bool,
        appended_by_call_id: HashMap<String, String>,
        fast_worker_streaming: Arc<tokio::sync::Notify>,
    }

    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _req: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 8,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }
        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 60)))
        }
        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if st.store.get(&id) {
                Ok(Response::new(cont_info(&id, "", 60)))
            } else {
                Err(Status::not_found("missing"))
            }
        }
        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let mut st = self.0.lock().unwrap();
            let deleted = st.store.delete(&req.into_inner().continuation_id);
            Ok(Response::new(DeleteContinuationResponse { deleted, ..Default::default() }))
        }
        async fn append(
            &self,
            req: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            let mut stream = req.into_inner();
            let mut call_id = String::new();
            let mut chunks = String::new();
            while let Ok(Some(msg)) = stream.message().await {
                match msg.payload {
                    Some(append_request::Payload::Header(h)) => call_id = h.tool_call_id,
                    Some(append_request::Payload::Chunk(chunk)) => chunks.push_str(&chunk.text),
                    None => {}
                }
            }
            let mut st = self.0.lock().unwrap();
            st.appended_by_call_id
                .entry(call_id)
                .or_default()
                .push_str(&chunks);
            let id = st.store.put("app");
            Ok(Response::new(AppendResponse {
                continuation: Some(cont_info(&id, "", 90)),
                prompt_tokens: 90,
                reused_tokens: 60,
                elapsed_ms: 1,
            }))
        }

        type SessionStream = ServerStream;
        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(16);

            tokio::spawn(async move {
                let first = match inbound.message().await {
                    Ok(Some(ev)) => ev,
                    _ => return,
                };
                let Some(session_client_event::Event::Start(start)) = first.event else {
                    return;
                };
                let is_worker = allowed_tools(&start).contains(&"finish");
                let delta: String = start
                    .delta_messages
                    .iter()
                    .flat_map(|m| m.parts.iter())
                    .filter_map(|p| match p.part.as_ref()? {
                        message_part::Part::Text(t) => Some(t.as_str()),
                        message_part::Part::ToolResult(tr) => Some(tr.content.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");

                if !is_worker {
                    let mut st = state.lock().unwrap();
                    let step = st.trunk_round;
                    st.trunk_round += 1;
                    let id = st.store.put("t");
                    drop(st);
                    if step == 0 {
                        send_tool_call_turn(
                            &tx,
                            &id,
                            vec![
                                (
                                    0,
                                    "sc-slow",
                                    "scout",
                                    json!({"question": "SLOW_SHELL_WORKER"}).to_string(),
                                ),
                                (
                                    1,
                                    "sc-fast",
                                    "scout",
                                    json!({"question": "FAST_STREAM_WORKER"}).to_string(),
                                ),
                            ],
                            120,
                        );
                    } else {
                        send_text_turn(&tx, &id, "Both parallel workers handled the steer.", 140);
                    }
                    return;
                }

                if delta.contains("SLOW_SHELL_WORKER")
                    || delta.contains("interrupted by user steering")
                {
                    let (step, id) = {
                        let mut st = state.lock().unwrap();
                        let s = st.slow_worker_round;
                        st.slow_worker_round += 1;
                        (s, st.store.put("ws"))
                    };
                    if step == 0 {
                        send_tool_call_turn(
                            &tx,
                            &id,
                            vec![(
                                0,
                                "sh-slow-blocked",
                                "shell",
                                json!({
                                    "command": "echo slow-started && sleep 30",
                                    "cwd": ".",
                                    "timeout_seconds": 30
                                })
                                .to_string(),
                            )],
                            125,
                        );
                    } else {
                        assert!(
                            delta.contains("interrupted by user steering")
                                && delta.contains("slow-started")
                                && delta.contains("Focus only on fast checks"),
                            "slow worker must receive interrupted tool result and steer: {delta}"
                        );
                        state
                            .lock()
                            .unwrap()
                            .saw_slow_worker_interrupted_and_steered = true;
                        send_finish_turn(
                            &tx,
                            &id,
                            json!({
                                "success": true,
                                "summary": "Slow worker pivoted after tool interrupt.",
                                "pins": []
                            }),
                            135,
                        );
                    }
                } else {
                    let (step, id, streaming_notify) = {
                        let mut st = state.lock().unwrap();
                        let s = st.fast_worker_round;
                        st.fast_worker_round += 1;
                        (s, st.store.put("wf"), st.fast_worker_streaming.clone())
                    };
                    match step {
                        0 => {
                            // Hold stream open so the steer wakes this worker first via
                            // `wait_for_steer` while the slow sibling is blocked inside `shell`.
                            streaming_notify.notify_one();
                            let _ = tx
                                .send(Ok(SessionServerEvent {
                                    sequence: 1,
                                    event: Some(session_server_event::Event::Started(
                                        TurnStarted {
                                            turn_id: "fast-worker-hold".into(),
                                            prompt_tokens: 100,
                                            reused_tokens: 80,
                                            speculative_grammar_active: true,
                                            parent_prefix_tokens: 80,
                                        },
                                    )),
                                }))
                                .await;
                            // Wait until client cancels this stream on steer arrival.
                            while let Ok(Some(_)) = inbound.message().await {}
                        }
                        1 => {
                            // Fast sibling has already consumed the steer; now run a quick shell
                            // command and confirm the batch's `Esc` interrupt for the slow sibling
                            // does not spuriously kill this worker's shell.
                            assert!(
                                delta.contains("Focus only on fast checks"),
                                "fast sibling must receive steer: {delta}"
                            );
                            send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "sh-fast-ok",
                                    "shell",
                                    json!({
                                        "command": "sleep 0.15 && echo fast-sibling-ok",
                                        "cwd": ".",
                                        "timeout_seconds": 10
                                    })
                                    .to_string(),
                                )],
                                130,
                            );
                        }
                        _ => {
                            // Single-shell success advances the continuation via `Append`, leaving
                            // `delta` empty on the follow-up turn; verify the appended output
                            // succeeded with zero spurious interruption.
                            let mut st = state.lock().unwrap();
                            assert!(
                                delta.is_empty(),
                                "succeeded single-shell should advance via Append with empty delta: {delta}"
                            );
                            let fast_appended = st
                                .appended_by_call_id
                                .get("sh-fast-ok")
                                .cloned()
                                .unwrap_or_default();
                            assert!(
                                fast_appended.contains("fast-sibling-ok")
                                    && fast_appended.contains("[exit code: 0]")
                                    && !fast_appended.contains("interrupted by user steering"),
                                "fast sibling shell must succeed without spurious interrupt: {fast_appended}"
                            );
                            st.saw_fast_worker_shell_succeeded = true;
                            drop(st);
                            send_finish_turn(
                                &tx,
                                &id,
                                json!({
                                    "success": true,
                                    "summary": "Fast sibling completed undisturbed.",
                                    "pins": []
                                }),
                                138,
                            );
                        }
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let fast_streaming = Arc::new(tokio::sync::Notify::new());
    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(32),
        trunk_round: 0,
        slow_worker_round: 0,
        fast_worker_round: 0,
        saw_slow_worker_interrupted_and_steered: false,
        saw_fast_worker_shell_succeeded: false,
        appended_by_call_id: HashMap::new(),
        fast_worker_streaming: fast_streaming.clone(),
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap()
        .with_workspace_backend(Arc::from(
            default_workspace_backend(repo.path()).expect("workspace backend"),
        ));

    let (_cancel_tx, cancel_rx) = watch::channel(false);
    let steer = SteerChannel::new();
    let steer_push = steer.clone();
    let steer_esc = steer.clone();
    let slow_shell_started = Arc::new(tokio::sync::Notify::new());
    let slow_shell_started_cb = slow_shell_started.clone();

    let driver = tokio::spawn(async move {
        // Wait until both the fast worker is streaming and the slow worker is running `shell`.
        fast_streaming.notified().await;
        slow_shell_started.notified().await;
        tokio::time::sleep(std::time::Duration::from_millis(80)).await;
        steer_push.push("Focus only on fast checks".into());
    });

    let mut saw_fast_worker_steered = false;
    let mut saw_pending_for_active_after_fast_consumed = false;
    let mut saw_fast_shell_card_ok = false;
    let started = std::time::Instant::now();
    let res = session
        .run_turn_steerable(
            "Run parallel scouts",
            AnswerFormat::None,
            cancel_rx,
            Some(steer),
            |ev| match ev {
                AgentEvent::WorkerToolCall { call_id, .. } if call_id == "sh-slow-blocked" => {
                    slow_shell_started_cb.notify_one();
                }
                AgentEvent::WorkerToolResult { card, .. } if card.call_id == "sh-fast-ok" => {
                    assert!(
                        !card.is_error && card.content.contains("fast-sibling-ok"),
                        "fast sibling shell card must succeed: {} | {}",
                        card.summary,
                        card.content
                    );
                    saw_fast_shell_card_ok = true;
                }
                AgentEvent::WorkerSteered {
                    worker_index: 1,
                    steer_id,
                    ..
                } => {
                    saw_fast_worker_steered = true;
                    // Fast sibling (worker 1) has already consumed the steer so
                    // `pending_undelivered()` is empty, yet `latest_pending_for_active_workers()`
                    // must still report `steer_id` so 1st `Esc` interrupts worker 0 instead of
                    // aborting the entire turn.
                    assert!(steer_esc.pending_undelivered().is_empty());
                    assert_eq!(
                        steer_esc.latest_pending_for_active_workers(),
                        Some(steer_id)
                    );
                    saw_pending_for_active_after_fast_consumed = true;
                    let s = steer_esc.clone();
                    tokio::spawn(async move {
                        // Give worker 1 a moment to enter its own `shell` call, then press Esc.
                        tokio::time::sleep(std::time::Duration::from_millis(40)).await;
                        s.interrupt_active_tools();
                    });
                }
                _ => {}
            },
            &AutoAllowApproval,
        )
        .await
        .unwrap();

    driver.await.unwrap();
    assert!(
        started.elapsed() < std::time::Duration::from_secs(10),
        "Esc must interrupt the blocked worker promptly"
    );
    assert!(!res.cancelled);
    assert_eq!(res.text, "Both parallel workers handled the steer.");
    assert!(saw_fast_worker_steered);
    assert!(saw_pending_for_active_after_fast_consumed);
    assert!(saw_fast_shell_card_ok);
    let st = state.lock().unwrap();
    assert!(st.saw_slow_worker_interrupted_and_steered);
    assert!(st.saw_fast_worker_shell_succeeded);
    drop(st);

    server_task.abort();
}

#[tokio::test]
async fn worker_threads_mark_ephemeral_and_evict_vram_up_to_parent_on_exit_and_failure() {
    struct State {
        store: BoundedMockStore,
        trunk_turns: usize,
        worker_start_ephemeral: Vec<bool>,
        trunk_start_ephemeral: Vec<bool>,
        append_ephemeral: Vec<bool>,
        deletes: Vec<(String, bool, String)>,
    }

    struct MockSvc(Arc<Mutex<State>>);

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _req: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 8,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }
        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 60)))
        }
        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if st.store.get(&id) {
                Ok(Response::new(cont_info(&id, "", 60)))
            } else {
                Err(Status::not_found("missing"))
            }
        }
        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let req = req.into_inner();
            let mut st = self.0.lock().unwrap();
            let deleted = st.store.delete(&req.continuation_id);
            st.deletes.push((
                req.continuation_id,
                req.evict_prefix_cache,
                req.evict_stop_continuation_id,
            ));
            Ok(Response::new(DeleteContinuationResponse {
                deleted,
                ..Default::default()
            }))
        }
        async fn append(
            &self,
            req: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            let mut stream = req.into_inner();
            let mut ephemeral = false;
            while let Ok(Some(msg)) = stream.message().await {
                if let Some(append_request::Payload::Header(h)) = msg.payload {
                    ephemeral = h.ephemeral_prefix_cache;
                }
            }
            let mut st = self.0.lock().unwrap();
            st.append_ephemeral.push(ephemeral);
            let id = st.store.put("w-app");
            Ok(Response::new(AppendResponse {
                continuation: Some(cont_info(&id, "", 95)),
                prompt_tokens: 95,
                reused_tokens: 80,
                elapsed_ms: 1,
            }))
        }

        type SessionStream = ServerStream;
        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(16);

            tokio::spawn(async move {
                let first = match inbound.message().await {
                    Ok(Some(ev)) => ev,
                    _ => return,
                };
                let Some(session_client_event::Event::Start(start)) = first.event else {
                    return;
                };
                let is_worker = allowed_tools(&start).contains(&"finish");
                let parent = start.parent_continuation_id.clone();

                let delta_text: String = start
                    .delta_messages
                    .iter()
                    .flat_map(|m| m.parts.iter())
                    .filter_map(|p| match p.part.as_ref()? {
                        message_part::Part::Text(t) => Some(t.as_str()),
                        message_part::Part::ToolResult(tr) => Some(tr.content.as_str()),
                        _ => None,
                    })
                    .collect();

                enum Action {
                    Trunk(usize, String),
                    FailRound2,
                    OkFinish(String),
                    OkShell(String),
                    FailRound1(String),
                }
                let action = {
                    let mut st = state.lock().unwrap();
                    if is_worker {
                        st.worker_start_ephemeral.push(start.ephemeral_prefix_cache);
                    } else {
                        st.trunk_start_ephemeral.push(start.ephemeral_prefix_cache);
                    }
                    if !is_worker {
                        st.trunk_turns += 1;
                        let turn = st.trunk_turns;
                        let cid = st.store.put("trunk");
                        Action::Trunk(turn, cid)
                    } else if parent.starts_with("w-fail-") {
                        Action::FailRound2
                    } else if parent.starts_with("w-app-") {
                        Action::OkFinish(st.store.put("w-ok-final"))
                    } else if delta_text.contains("ACTIVE CALL 1 OF 2") {
                        Action::OkShell(st.store.put("w-ok-1"))
                    } else {
                        Action::FailRound1(st.store.put("w-fail"))
                    }
                };

                match action {
                    Action::Trunk(turn, cid) => {
                        let _ = tx
                            .send(Ok(SessionServerEvent {
                                sequence: 1,
                                event: Some(session_server_event::Event::Started(TurnStarted {
                                    turn_id: format!("t-{turn}"),
                                    prompt_tokens: 60,
                                    reused_tokens: 60,
                                    speculative_grammar_active: true,
                                    parent_prefix_tokens: 60,
                                })),
                            }))
                            .await;
                        if turn == 1 {
                            // Dispatch two parallel scouts: one runs shell (Append) + finish,
                            // the second fails with a session error on round 2.
                            let _ = tx
                                .send(Ok(SessionServerEvent {
                                    sequence: 2,
                                    event: Some(session_server_event::Event::ToolCallDelta(
                                        ToolCallDelta {
                                            call_index: 0,
                                            id: "call-ok".into(),
                                            name: "scout".into(),
                                            arguments_delta: String::new(),
                                            completed: true,
                                            arguments_json: r#"{"question":"run ok shell"}"#.into(),
                                        },
                                    )),
                                }))
                                .await;
                            let _ = tx
                                .send(Ok(SessionServerEvent {
                                    sequence: 3,
                                    event: Some(session_server_event::Event::ToolCallDelta(
                                        ToolCallDelta {
                                            call_index: 1,
                                            id: "call-fail".into(),
                                            name: "scout".into(),
                                            arguments_delta: String::new(),
                                            completed: true,
                                            arguments_json: r#"{"question":"fail on round 2"}"#
                                                .into(),
                                        },
                                    )),
                                }))
                                .await;
                        } else {
                            let _ = tx
                                .send(Ok(SessionServerEvent {
                                    sequence: 2,
                                    event: Some(session_server_event::Event::TextDelta(
                                        TextDelta {
                                            text: "Done.".into(),
                                        },
                                    )),
                                }))
                                .await;
                        }
                        let _ = tx
                            .send(Ok(SessionServerEvent {
                                sequence: 4,
                                event: Some(session_server_event::Event::Completed(
                                    TurnCompleted {
                                        continuation: Some(cont_info(&cid, &parent, 70)),
                                        finish_reason: if turn == 1 {
                                            "tool_calls".into()
                                        } else {
                                            "stop".into()
                                        },
                                        prompt_tokens: 60,
                                        reused_tokens: 60,
                                        output_tokens: 10,
                                        ttft_ms: 1,
                                        elapsed_ms: 1,
                                    },
                                )),
                            }))
                            .await;
                    }
                    Action::FailRound2 => {
                        let _ = tx
                            .send(Ok(SessionServerEvent {
                                sequence: 1,
                                event: Some(session_server_event::Event::Error(
                                    crate::proto::SessionError {
                                        code: "internal".into(),
                                        message: "simulated worker round 2 failure".into(),
                                    },
                                )),
                            }))
                            .await;
                    }
                    Action::OkFinish(cid) => {
                        let _ = tx
                            .send(Ok(SessionServerEvent {
                                sequence: 1,
                                event: Some(session_server_event::Event::Started(TurnStarted {
                                    turn_id: "w-ok-2".into(),
                                    prompt_tokens: 95,
                                    reused_tokens: 95,
                                    speculative_grammar_active: true,
                                    parent_prefix_tokens: 95,
                                })),
                            }))
                            .await;
                        let _ = tx
                            .send(Ok(SessionServerEvent {
                                sequence: 2,
                                event: Some(session_server_event::Event::ToolCallDelta(
                                    ToolCallDelta {
                                        call_index: 0,
                                        id: "fin-1".into(),
                                        name: "finish".into(),
                                        arguments_delta: String::new(),
                                        completed: true,
                                        arguments_json: r#"{"success":true,"summary":"ok","pins":[]}"#
                                            .into(),
                                    },
                                )),
                            }))
                            .await;
                        let _ = tx
                            .send(Ok(SessionServerEvent {
                                sequence: 3,
                                event: Some(session_server_event::Event::Completed(
                                    TurnCompleted {
                                        continuation: Some(cont_info(&cid, &parent, 105)),
                                        finish_reason: "tool_calls".into(),
                                        prompt_tokens: 95,
                                        reused_tokens: 95,
                                        output_tokens: 10,
                                        ttft_ms: 1,
                                        elapsed_ms: 1,
                                    },
                                )),
                            }))
                            .await;
                    }
                    Action::OkShell(cid) => {
                        let _ = tx
                            .send(Ok(SessionServerEvent {
                                sequence: 1,
                                event: Some(session_server_event::Event::Started(TurnStarted {
                                    turn_id: "w-ok-1".into(),
                                    prompt_tokens: 80,
                                    reused_tokens: 70,
                                    speculative_grammar_active: true,
                                    parent_prefix_tokens: 70,
                                })),
                            }))
                            .await;
                        let _ = tx
                            .send(Ok(SessionServerEvent {
                                sequence: 2,
                                event: Some(session_server_event::Event::ToolCallDelta(
                                    ToolCallDelta {
                                        call_index: 0,
                                        id: "sh-1".into(),
                                        name: "shell".into(),
                                        arguments_delta: String::new(),
                                        completed: true,
                                        arguments_json: r#"{"command":"echo ok"}"#.into(),
                                    },
                                )),
                            }))
                            .await;
                        let _ = tx
                            .send(Ok(SessionServerEvent {
                                sequence: 3,
                                event: Some(session_server_event::Event::Completed(
                                    TurnCompleted {
                                        continuation: Some(cont_info(&cid, &parent, 85)),
                                        finish_reason: "tool_calls".into(),
                                        prompt_tokens: 80,
                                        reused_tokens: 70,
                                        output_tokens: 5,
                                        ttft_ms: 1,
                                        elapsed_ms: 1,
                                    },
                                )),
                            }))
                            .await;
                    }
                    Action::FailRound1(cid) => {
                        let _ = tx
                            .send(Ok(SessionServerEvent {
                                sequence: 1,
                                event: Some(session_server_event::Event::Started(TurnStarted {
                                    turn_id: "w-fail-1".into(),
                                    prompt_tokens: 80,
                                    reused_tokens: 70,
                                    speculative_grammar_active: true,
                                    parent_prefix_tokens: 70,
                                })),
                            }))
                            .await;
                        let _ = tx
                            .send(Ok(SessionServerEvent {
                                sequence: 2,
                                event: Some(session_server_event::Event::ToolCallDelta(
                                    ToolCallDelta {
                                        call_index: 0,
                                        id: "rd-1".into(),
                                        name: "read".into(),
                                        arguments_delta: String::new(),
                                        completed: true,
                                        arguments_json: r#"{"path":"hello.txt"}"#.into(),
                                    },
                                )),
                            }))
                            .await;
                        let _ = tx
                            .send(Ok(SessionServerEvent {
                                sequence: 3,
                                event: Some(session_server_event::Event::Completed(
                                    TurnCompleted {
                                        continuation: Some(cont_info(&cid, &parent, 85)),
                                        finish_reason: "tool_calls".into(),
                                        prompt_tokens: 80,
                                        reused_tokens: 70,
                                        output_tokens: 5,
                                        ttft_ms: 1,
                                        elapsed_ms: 1,
                                    },
                                )),
                            }))
                            .await;
                    }
                }
            });

            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(64),
        trunk_turns: 0,
        worker_start_ephemeral: Vec::new(),
        trunk_start_ephemeral: Vec::new(),
        append_ephemeral: Vec::new(),
        deletes: Vec::new(),
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;
    let tmp = tempfile::TempDir::new().unwrap();
    let repo = tmp.path().join("repo");
    fs::create_dir_all(&repo).unwrap();
    fs::write(repo.join("hello.txt"), "hello\n").unwrap();

    let mut cfg = HarnessConfig::new(repo);
    cfg.allow_unsafe = true;
    cfg.session_store_dir = Some(tmp.path().join("sessions"));
    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap();
    let (_cancel_tx, cancel_rx) = watch::channel(false);

    let res = session
        .run_turn("check repo", AnswerFormat::None, cancel_rx, &mut |_| {}, &AutoAllowApproval)
        .await
        .unwrap();
    assert_eq!(res.text, "Done.");

    let st = state.lock().unwrap();
    assert!(
        !st.trunk_start_ephemeral.is_empty() && st.trunk_start_ephemeral.iter().all(|&e| !e),
        "trunk turns must not set ephemeral_prefix_cache: {:?}",
        st.trunk_start_ephemeral
    );
    assert!(
        st.worker_start_ephemeral.len() >= 4 && st.worker_start_ephemeral.iter().all(|&e| e),
        "all worker turns must set ephemeral_prefix_cache: {:?}",
        st.worker_start_ephemeral
    );
    assert!(
        !st.append_ephemeral.is_empty() && st.append_ephemeral.iter().all(|&e| e),
        "worker Append calls must set ephemeral_prefix_cache: {:?}",
        st.append_ephemeral
    );

    // Intermediate worker advances delete with evict_prefix_cache=true stopping at the successor
    // continuation so exact prefixes stay cached while diverged tail side-leaves evict immediately.
    assert!(
        st.deletes.iter().any(|(id, evict, stop)| {
            id.starts_with("w-ok-1") && *evict && stop.starts_with("w-app-")
        }),
        "intermediate worker round->Append advance must evict stopping at Append successor: {:?}",
        st.deletes
    );
    assert!(
        st.deletes.iter().any(|(id, evict, stop)| {
            id.starts_with("w-app-") && *evict && stop.starts_with("w-ok-final-")
        }),
        "Append->next-round advance must evict stopping at next-round successor: {:?}",
        st.deletes
    );
    // Final worker exits (both normal finish and error) evict VRAM up to the trunk parent.
    assert!(
        st.deletes.iter().any(|(id, evict, stop)| {
            id.starts_with("w-ok-final-") && *evict && stop.starts_with("trunk-")
        }),
        "successful worker exit must evict VRAM up to trunk continuation: {:?}",
        st.deletes
    );
    assert!(
        st.deletes.iter().any(|(id, evict, stop)| {
            id.starts_with("w-fail-") && *evict && stop.starts_with("trunk-")
        }),
        "failed worker exit must evict VRAM up to trunk continuation: {:?}",
        st.deletes
    );
    drop(st);

    server_task.abort();
}

#[test]
fn worker_thinking_guard_emits_one_record_per_transition_and_clears_on_drop() {
    let (event_tx, mut event_rx) = mpsc::unbounded_channel();
    {
        let mut thinking = WorkerThinkingGuard {
            target: WorkerThinkingTarget {
                event_tx: &event_tx,
                fork_id: "fork-7",
                worker_index: 2,
            },
            active: false,
            reasoning_flushed_at: None,
        };
        // Repeated reasoning deltas inside one thinking phase emit nothing further.
        thinking.set(true);
        thinking.set(true);
        thinking.set(true);
        thinking.set(false);
        thinking.set(false);
        thinking.set(true);
    }

    let mut events = Vec::new();
    while let Ok(ev) = event_rx.try_recv() {
        events.push(ev);
    }
    assert_eq!(
        events,
        vec![
            AgentEvent::WorkerThinking {
                fork_id: "fork-7".into(),
                worker_index: 2,
                active: true,
            },
            AgentEvent::WorkerThinking {
                fork_id: "fork-7".into(),
                worker_index: 2,
                active: false,
            },
            AgentEvent::WorkerThinking {
                fork_id: "fork-7".into(),
                worker_index: 2,
                active: true,
            },
            AgentEvent::WorkerThinking {
                fork_id: "fork-7".into(),
                worker_index: 2,
                active: false,
            },
        ],
        "one record per reasoning-phase transition plus the clear a drop emits"
    );
}

#[test]
fn worker_reasoning_snapshots_are_throttled_and_carry_a_bounded_tail() {
    let (event_tx, mut event_rx) = mpsc::unbounded_channel();
    let mut thinking = WorkerThinkingGuard {
        target: WorkerThinkingTarget {
            event_tx: &event_tx,
            fork_id: "fork-7",
            worker_index: 1,
        },
        active: false,
        reasoning_flushed_at: None,
    };
    let drain = |rx: &mut mpsc::UnboundedReceiver<AgentEvent>| {
        let mut events = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            events.push(ev);
        }
        events
    };

    // The first observation of a phase emits at once; observations inside the flush interval are
    // folded into that record instead of emitting one record per reasoning delta.
    thinking.set(true);
    thinking.observe_reasoning("first thought\n");
    thinking.observe_reasoning("first thought\nsecond thought\n");
    assert_eq!(
        drain(&mut event_rx),
        vec![
            AgentEvent::WorkerThinking {
                fork_id: "fork-7".into(),
                worker_index: 1,
                active: true,
            },
            AgentEvent::WorkerReasoning {
                fork_id: "fork-7".into(),
                worker_index: 1,
                tail: "first thought\n".into(),
            },
        ],
        "one snapshot per flush interval, carrying the reasoning text seen so far"
    );

    // A snapshot taken after the interval carries only the newest WORKER_REASONING_TAIL_CHARS
    // characters of the reasoning text.
    thinking.reasoning_flushed_at = Some(Instant::now() - WORKER_REASONING_FLUSH_INTERVAL);
    let reasoning = format!("{}newest text", "a".repeat(WORKER_REASONING_TAIL_CHARS));
    thinking.observe_reasoning(&reasoning);
    let events = drain(&mut event_rx);
    let [AgentEvent::WorkerReasoning { tail, .. }] = events.as_slice() else {
        panic!("expected one reasoning snapshot for the current phase: {events:?}");
    };
    assert_eq!(tail.chars().count(), WORKER_REASONING_TAIL_CHARS);
    assert!(
        tail.ends_with("newest text") && tail.starts_with('a'),
        "the snapshot is the tail of the reasoning text: {tail}"
    );

    // A new phase starts with an immediate snapshot rather than waiting for the interval.
    thinking.set(false);
    thinking.set(true);
    thinking.observe_reasoning("second phase\n");
    let events = drain(&mut event_rx);
    assert_eq!(
        events,
        vec![
            AgentEvent::WorkerThinking {
                fork_id: "fork-7".into(),
                worker_index: 1,
                active: false,
            },
            AgentEvent::WorkerThinking {
                fork_id: "fork-7".into(),
                worker_index: 1,
                active: true,
            },
            AgentEvent::WorkerReasoning {
                fork_id: "fork-7".into(),
                worker_index: 1,
                tail: "second phase\n".into(),
            },
        ],
        "entering a reasoning phase resets the flush interval"
    );
}

#[tokio::test]
async fn worker_thinking_events_track_each_reasoning_phase_transition() {
    struct State {
        store: BoundedMockStore,
        trunk_round: usize,
        worker_round: usize,
    }
    struct MockSvc(Arc<Mutex<State>>);

    /// Streams one worker round: a reasoning phase, then the single tool call that ends it.
    fn send_worker_reasoning_turn(
        tx: &mpsc::Sender<Result<SessionServerEvent, Status>>,
        cont_id: &str,
        reasoning: &[&str],
        call: (&str, &str, String),
        prompt_tokens: u64,
    ) {
        let _ = tx.try_send(Ok(SessionServerEvent {
            sequence: 1,
            event: Some(session_server_event::Event::Started(TurnStarted {
                turn_id: format!("t-{cont_id}"),
                prompt_tokens,
                reused_tokens: prompt_tokens / 2,
                speculative_grammar_active: true,
                parent_prefix_tokens: prompt_tokens / 2,
            })),
        }));
        let mut seq = 2u64;
        for chunk in reasoning {
            let _ = tx.try_send(Ok(SessionServerEvent {
                sequence: seq,
                event: Some(session_server_event::Event::ReasoningDelta(
                    ReasoningDelta {
                        text: (*chunk).to_owned(),
                    },
                )),
            }));
            seq += 1;
        }
        let _ = tx.try_send(Ok(SessionServerEvent {
            sequence: seq,
            event: Some(session_server_event::Event::ToolCallDelta(ToolCallDelta {
                call_index: 0,
                id: call.0.to_owned(),
                name: call.1.to_owned(),
                arguments_delta: String::new(),
                completed: true,
                arguments_json: call.2,
            })),
        }));
        seq += 1;
        let _ = tx.try_send(Ok(SessionServerEvent {
            sequence: seq,
            event: Some(session_server_event::Event::Completed(TurnCompleted {
                continuation: Some(cont_info(cont_id, "", prompt_tokens + 20)),
                finish_reason: "tool_calls".into(),
                prompt_tokens,
                reused_tokens: prompt_tokens / 2,
                output_tokens: 20,
                ttft_ms: 5,
                elapsed_ms: 10,
            })),
        }));
    }

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 16_384,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut st = self.0.lock().unwrap();
            st.store.created_requests.push(req.into_inner());
            let id = st.store.put("root");
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.get(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(cont_info(&id, "", 100)))
        }

        async fn delete_continuation(
            &self,
            req: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            let id = req.into_inner().continuation_id;
            let mut st = self.0.lock().unwrap();
            if !st.store.delete(&id) {
                return Err(Status::not_found(format!("continuation {id:?} not found")));
            }
            Ok(Response::new(DeleteContinuationResponse {
                deleted: true,
                ..Default::default()
            }))
        }

        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unreachable!("the scenario runs no worker shell call")
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let state = self.0.clone();
            let (tx, rx) = mpsc::channel(32);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    let Some(session_client_event::Event::Start(start)) = msg.event else {
                        continue;
                    };
                    let tools = allowed_tools(&start);
                    let parent = start.parent_continuation_id.clone();
                    let mut st = state.lock().unwrap();
                    if !st.store.get(&parent) {
                        send_session_error(&tx, "not_found", "missing parent".to_owned());
                        continue;
                    }
                    if tools.contains(&"scout") {
                        let round = st.trunk_round;
                        st.trunk_round += 1;
                        let id = st.store.put("t");
                        drop(st);
                        if round == 0 {
                            send_tool_call_turn(
                                &tx,
                                &id,
                                vec![(
                                    0,
                                    "exp-1",
                                    "scout",
                                    json!({"question": "Inspect the parser"}).to_string(),
                                )],
                                140,
                            );
                        } else {
                            send_text_turn(&tx, &id, "Scout finished.", 180);
                        }
                    } else {
                        let round = st.worker_round;
                        st.worker_round += 1;
                        let id = st.store.put("w");
                        drop(st);
                        if round == 0 {
                            send_worker_reasoning_turn(
                                &tx,
                                &id,
                                &["Checking lib.rs first.\n", "Reading the parser.\n"],
                                ("r-1", "read", json!({"path": "lib.rs"}).to_string()),
                                150,
                            );
                        } else {
                            send_worker_reasoning_turn(
                                &tx,
                                &id,
                                &["The parser is clean.\n"],
                                (
                                    "fin-0",
                                    "finish",
                                    json!({"success": true, "summary": "parser is clean", "pins": []})
                                        .to_string(),
                                ),
                                170,
                            );
                        }
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    init_git_repo(repo.path());

    let state = Arc::new(Mutex::new(State {
        store: BoundedMockStore::new(32),
        trunk_round: 0,
        worker_round: 0,
    }));
    let (_addr, client, server_task) = spawn_mock_service(MockSvc(state.clone())).await;

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.allow_unsafe = true;

    let mut session = AgentSession::connect_with_client(cfg, client).await.unwrap();
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    let mut events = Vec::new();
    let res = session
        .run_turn(
            "Inspect the parser",
            AnswerFormat::None,
            cancel_rx,
            |ev| events.push(ev),
            &AutoAllowApproval,
        )
        .await
        .unwrap();
    assert_eq!(res.text, "Scout finished.");

    let scout_fork = events
        .iter()
        .find_map(|ev| match ev {
            AgentEvent::ForkStarted {
                fork_id,
                kind: ForkKind::Scout,
                ..
            } => Some(fork_id.clone()),
            _ => None,
        })
        .expect("the trunk started a scout fork");
    let thinking: Vec<(String, u32, bool)> = events
        .iter()
        .filter_map(|ev| match ev {
            AgentEvent::WorkerThinking {
                fork_id,
                worker_index,
                active,
            } => Some((fork_id.clone(), *worker_index, *active)),
            _ => None,
        })
        .collect();
    assert_eq!(
        thinking
            .iter()
            .map(|(fork_id, worker_index, active)| (fork_id == &scout_fork, *worker_index, *active))
            .collect::<Vec<_>>(),
        vec![
            (true, 0, true),
            (true, 0, false),
            (true, 0, true),
            (true, 0, false),
        ],
        "each worker round reports one reasoning start and one clear: {thinking:?}"
    );
    let reasoning: Vec<String> = events
        .iter()
        .filter_map(|ev| match ev {
            AgentEvent::WorkerReasoning {
                fork_id,
                worker_index,
                tail,
            } if fork_id == &scout_fork && *worker_index == 0 => Some(tail.clone()),
            _ => None,
        })
        .collect();
    assert!(
        reasoning.len() >= 2,
        "each worker round reports its reasoning text: {reasoning:?}"
    );
    assert!(
        reasoning[0].contains("Checking lib.rs first."),
        "the first snapshot carries the round's reasoning: {reasoning:?}"
    );
    assert!(
        reasoning
            .iter()
            .any(|tail| tail.contains("The parser is clean.")),
        "the second round's snapshot carries its own reasoning: {reasoning:?}"
    );
    assert!(
        reasoning
            .iter()
            .all(|tail| tail.chars().count() <= WORKER_REASONING_TAIL_CHARS),
        "every snapshot is bounded to the reasoning tail: {reasoning:?}"
    );

    let position = |pred: &dyn Fn(&AgentEvent) -> bool| {
        events
            .iter()
            .position(pred)
            .expect("event present in the turn stream")
    };
    let first_thinking = position(&|ev| {
        matches!(
            ev,
            AgentEvent::WorkerThinking {
                worker_index: 0,
                active: true,
                ..
            }
        )
    });
    let tool_call_delta_clear = position(&|ev| {
        matches!(
            ev,
            AgentEvent::WorkerThinking {
                worker_index: 0,
                active: false,
                ..
            }
        )
    });
    let worker_tool_call = position(&|ev| {
        matches!(
            ev,
            AgentEvent::WorkerToolCall { name, .. } if name == "read"
        )
    });
    assert!(
        first_thinking < tool_call_delta_clear && tool_call_delta_clear < worker_tool_call,
        "the reasoning phase opens and closes before the worker invokes its tool: {events:#?}"
    );

    server_task.abort();
}

#[tokio::test]
async fn rewind_rejects_unreplayable_checkpoints_on_both_paths_and_clears_on_compaction() {
    struct MockSvc {
        created: Arc<Mutex<usize>>,
    }

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 1000,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            _: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let mut n = self.created.lock().unwrap();
            *n += 1;
            Ok(Response::new(cont_info(&format!("cont-{n}"), "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            Ok(Response::new(cont_info(
                &req.into_inner().continuation_id,
                "",
                100,
            )))
        }

        async fn delete_continuation(
            &self,
            _: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            Ok(Response::new(DeleteContinuationResponse {
                deleted: true,
                ..Default::default()
            }))
        }

        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unreachable!()
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            req: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut inbound = req.into_inner();
            let (tx, rx) = mpsc::channel(8);
            tokio::spawn(async move {
                while let Some(Ok(msg)) = inbound.next().await {
                    if matches!(msg.event, Some(session_client_event::Event::Start(_))) {
                        send_text_turn(&tx, "cont-summary", "handoff summary", 900);
                    }
                }
            });
            Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
        }
    }

    let (_addr, client, server_task) = spawn_mock_service(MockSvc {
        created: Arc::new(Mutex::new(0)),
    })
    .await;
    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.compaction_threshold = 0.8;

    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap();
    let fp = AgentSession::prefix_fingerprint(&session.config, &session.capabilities);
    session.record.transcript_fallback = vec![StoredMessage {
        role: "user".into(),
        text: "hello".into(),
        reasoning: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
        tool_name: None,
        is_error: false,
        image_urls: Vec::new(),
    }];

    // Fast path: matching prefix_fingerprint and live continuation in mock server.
    session.record.checkpoints = vec![TurnCheckpoint {
        turn_index: 1,
        continuation_id: "cont-live".into(),
        transcript_len: 5,
        git_tree_oid: None,
        summary: "hello".into(),
        created_unix_ms: 1,
        prefix_fingerprint: Some(fp),
    }];
    let err = session.rewind(Some(1)).await.unwrap_err();
    assert!(
        matches!(err, HarnessError::Session { ref code, .. } if code == "CHECKPOINT_UNREPLAYABLE"),
        "expected fast-path CHECKPOINT_UNREPLAYABLE, got {err:?}"
    );
    assert_eq!(session.record.transcript_fallback.len(), 1);
    assert_eq!(session.record.checkpoints.len(), 1);

    // Rebuild path: mismatched prefix_fingerprint.
    session.record.checkpoints[0].prefix_fingerprint = Some("stale-fp".into());
    let err = session.rewind(Some(1)).await.unwrap_err();
    assert!(
        matches!(err, HarnessError::Session { ref code, .. } if code == "CHECKPOINT_UNREPLAYABLE"),
        "expected rebuild-path CHECKPOINT_UNREPLAYABLE, got {err:?}"
    );

    // Compaction clears pre-compaction checkpoints so subsequent rewind returns NoCheckpoints.
    session.last_prompt_tokens = 900;
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    let mut events = Vec::new();
    session
        .compact_if_needed(&cancel_rx, &mut |ev| events.push(ev))
        .await
        .unwrap();
    assert!(session.record.checkpoints.is_empty());
    assert!(matches!(
        session.rewind(None).await,
        Err(HarnessError::NoCheckpoints)
    ));

    server_task.abort();
}

#[tokio::test]
async fn rewind_persists_before_worktree_restore_and_repersists_on_git_error() {
    struct MockSvc;

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 1000,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            _: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            Ok(Response::new(cont_info("cont-init", "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            Ok(Response::new(cont_info(
                &req.into_inner().continuation_id,
                "",
                100,
            )))
        }

        async fn delete_continuation(
            &self,
            _: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            Ok(Response::new(DeleteContinuationResponse {
                deleted: true,
                ..Default::default()
            }))
        }

        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unreachable!()
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            _: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            unreachable!()
        }
    }

    let (_addr, client, server_task) = spawn_mock_service(MockSvc).await;
    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    let status = std::process::Command::new("git")
        .arg("-C")
        .arg(repo.path())
        .args(["init", "-q"])
        .status()
        .unwrap();
    assert!(status.success());
    let file_path = repo.path().join("file.txt");
    std::fs::write(&file_path, "before\n").unwrap();
    let before_oid = capture_git_tree_oid(repo.path()).expect("git tree oid");
    std::fs::write(&file_path, "after\n").unwrap();

    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap();
    let fp = AgentSession::prefix_fingerprint(&session.config, &session.capabilities);
    let make_msg = |text: &str| StoredMessage {
        role: "user".into(),
        text: text.into(),
        reasoning: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
        tool_name: None,
        is_error: false,
        image_urls: Vec::new(),
    };
    session.record.transcript_fallback = vec![make_msg("turn-1"), make_msg("turn-2")];
    session.record.checkpoints = vec![TurnCheckpoint {
        turn_index: 1,
        continuation_id: "cont-init".into(),
        transcript_len: 1,
        git_tree_oid: Some(before_oid),
        summary: "turn-1".into(),
        created_unix_ms: 1,
        prefix_fingerprint: Some(fp),
    }];
    let (_, rev) = session
        .store
        .save_session_with_revision(&session.record)
        .unwrap();
    session.persisted_revision = Some(rev);

    // Case 1: if persisting the rewound record fails, the worktree must remain untouched.
    let manifest_path = session
        .store
        .repo_dir()
        .join(format!("{}.json", session.record.session_id));
    let backup = std::fs::read(&manifest_path).unwrap();
    std::fs::remove_file(&manifest_path).unwrap();
    std::fs::create_dir(&manifest_path).unwrap();
    let save_err = session.rewind(Some(1)).await.unwrap_err();
    assert!(!save_err.to_string().is_empty());
    assert_eq!(std::fs::read_to_string(&file_path).unwrap(), "after\n");

    // Restore manifest and verify Case 2: if worktree restore fails after saving the candidate,
    // the pre-rewind record is re-persisted so memory and disk stay aligned.
    std::fs::remove_dir(&manifest_path).unwrap();
    std::fs::write(&manifest_path, backup).unwrap();
    session.record.checkpoints[0].git_tree_oid = Some("0".repeat(40));
    let git_err = session.rewind(Some(1)).await.unwrap_err();
    assert!(!git_err.to_string().is_empty());
    let reloaded = session
        .store
        .load_session(&session.record.session_id)
        .unwrap();
    assert_eq!(reloaded.transcript_fallback.len(), 2);
    assert_eq!(reloaded.checkpoints.len(), 1);
    assert_eq!(session.record.transcript_fallback.len(), 2);
    assert_eq!(session.record.checkpoints.len(), 1);
    assert_eq!(std::fs::read_to_string(&file_path).unwrap(), "after\n");

    server_task.abort();
}

#[tokio::test]
async fn rewind_fast_path_persists_checkpoint_matched_fingerprint() {
    struct MockSvc;

    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 1000,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }

        async fn create_continuation(
            &self,
            _: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            Ok(Response::new(cont_info("cont-init", "", 100)))
        }

        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            Ok(Response::new(cont_info(
                &req.into_inner().continuation_id,
                "",
                100,
            )))
        }

        async fn delete_continuation(
            &self,
            _: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            Ok(Response::new(DeleteContinuationResponse {
                deleted: true,
                ..Default::default()
            }))
        }

        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unreachable!()
        }

        type SessionStream = ServerStream;

        async fn session(
            &self,
            _: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            unreachable!()
        }
    }

    let (_addr, client, server_task) = spawn_mock_service(MockSvc).await;
    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap();
    let expected_fp = AgentSession::prefix_fingerprint(&session.config, &session.capabilities);
    let stale_fp = "stale-fingerprint-from-prior-agents-md".to_owned();
    assert_ne!(expected_fp, stale_fp);

    let make_msg = |text: &str| StoredMessage {
        role: "user".into(),
        text: text.into(),
        reasoning: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
        tool_name: None,
        is_error: false,
        image_urls: Vec::new(),
    };
    session.record.transcript_fallback = vec![make_msg("turn-1"), make_msg("turn-2")];
    session.record.prefix_fingerprint = Some(stale_fp);
    session.record.checkpoints = vec![TurnCheckpoint {
        turn_index: 1,
        continuation_id: "cont-cp-1".into(),
        transcript_len: 1,
        git_tree_oid: None,
        summary: "turn-1".into(),
        created_unix_ms: 1,
        prefix_fingerprint: Some(expected_fp.clone()),
    }];
    let (_, rev) = session
        .store
        .save_session_with_revision(&session.record)
        .unwrap();
    session.persisted_revision = Some(rev);

    session.rewind(Some(1)).await.unwrap();
    assert_eq!(session.record.continuation_id, "cont-cp-1");
    assert_eq!(
        session.record.prefix_fingerprint.as_deref(),
        Some(expected_fp.as_str())
    );
    let reloaded = session
        .store
        .load_session(&session.record.session_id)
        .unwrap();
    assert_eq!(
        reloaded.prefix_fingerprint.as_deref(),
        Some(expected_fp.as_str())
    );

    server_task.abort();
}

#[tokio::test]
async fn rewind_recovers_pending_intent_and_previous_generation_on_reopen() {
    struct MockSvc;
    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 1000,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }
        async fn create_continuation(
            &self,
            _: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            Ok(Response::new(cont_info("cont-reopen", "", 100)))
        }
        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            Ok(Response::new(cont_info(
                &req.into_inner().continuation_id,
                "",
                100,
            )))
        }
        async fn delete_continuation(
            &self,
            _: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            Ok(Response::new(DeleteContinuationResponse {
                deleted: true,
                ..Default::default()
            }))
        }
        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unreachable!()
        }
        type SessionStream = ServerStream;
        async fn session(
            &self,
            _: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            unreachable!()
        }
    }

    let repo = TempDir::new().unwrap();
    init_git_repo(repo.path());
    let file_path = repo.path().join("tracked.txt");
    std::fs::write(&file_path, "before\n").unwrap();
    let before_oid = crate::session_store::capture_git_tree_oid(repo.path()).unwrap();
    std::fs::write(&file_path, "after\n").unwrap();

    let store_dir = TempDir::new().unwrap();
    let store = SessionStore::with_base_dir(store_dir.path().to_path_buf(), repo.path());
    let mut record = SessionRecord {
        session_id: "sess-interrupted-rewind".into(),
        continuation_id: "cont-full".into(),
        git_tree_oid: None,
        model_id: "mock-model".into(),
        prefix_fingerprint: None,
        created_unix_ms: 1,
        updated_unix_ms: 1,
        title: "interrupted".into(),
        transcript_fallback: vec![StoredMessage {
            role: "user".into(),
            text: "turn-1".into(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
            is_error: false,
            image_urls: Vec::new(),
        }],
        checkpoints: Vec::new(),
        pending_rewind: None,
    };
    let (_, _initial_rev) = store.save_session_with_revision(&record).unwrap();
    let old_log = store
        .repo_dir()
        .join(format!("{}.transcript.1.jsonl", record.session_id));
    assert!(old_log.exists());

    // Simulate process exit after staging the rewind manifest but before running git restore.
    record.transcript_fallback.clear();
    let (_, _staged_rev, prev_gen) = store
        .save_session_staged_rewind(&record, &before_oid)
        .unwrap();
    assert_eq!(prev_gen, Some(1));
    assert!(
        old_log.exists(),
        "previous generation log must stay on disk until restore completes"
    );
    let staged = store.load_session(&record.session_id).unwrap();
    assert!(staged.pending_rewind.is_some());
    assert_eq!(std::fs::read_to_string(&file_path).unwrap(), "after\n");

    let (_addr, client, server_task) = spawn_mock_service(MockSvc).await;
    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.resume_session_id = Some(record.session_id.clone());
    let reopened = AgentSession::connect_with_client_deferred(cfg, client)
        .await
        .unwrap();
    assert_eq!(std::fs::read_to_string(&file_path).unwrap(), "before\n");
    assert!(reopened.record.pending_rewind.is_none());
    assert!(
        !old_log.exists(),
        "previous generation log should be retired once restore completes"
    );
    server_task.abort();
}

#[tokio::test]
async fn rewind_rejects_legacy_checkpoint_against_compacted_transcript() {
    struct MockSvc;
    #[tonic::async_trait]
    impl ContinuationService for MockSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 1000,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }
        async fn create_continuation(
            &self,
            _: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            Ok(Response::new(cont_info("cont-init", "", 100)))
        }
        async fn get_continuation(
            &self,
            req: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            Ok(Response::new(cont_info(
                &req.into_inner().continuation_id,
                "",
                100,
            )))
        }
        async fn delete_continuation(
            &self,
            _: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            Ok(Response::new(DeleteContinuationResponse {
                deleted: true,
                ..Default::default()
            }))
        }
        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unreachable!()
        }
        type SessionStream = ServerStream;
        async fn session(
            &self,
            _: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            unreachable!()
        }
    }

    let (_addr, client, server_task) = spawn_mock_service(MockSvc).await;
    let repo = TempDir::new().unwrap();
    let store_dir = TempDir::new().unwrap();
    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap();
    let make_msg = |role: &str, text: &str| StoredMessage {
        role: role.into(),
        text: text.into(),
        reasoning: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
        tool_name: None,
        is_error: false,
        image_urls: Vec::new(),
    };
    session.record.transcript_fallback = vec![
        make_msg("user", "Compacted session context:\nGoal: keep going\n"),
        make_msg("user", "later user message"),
        make_msg("assistant", "later assistant answer"),
    ];
    session.record.checkpoints = vec![TurnCheckpoint {
        turn_index: 1,
        continuation_id: "cont-old".into(),
        transcript_len: 2, // In range of the compacted transcript, but from pre-compaction history.
        git_tree_oid: None,
        summary: "stale pre-compaction checkpoint".into(),
        created_unix_ms: 1,
        prefix_fingerprint: None,
    }];
    let err = session.rewind(Some(1)).await.unwrap_err();
    match err {
        HarnessError::Session { code, .. } => assert_eq!(code, "CHECKPOINT_UNREPLAYABLE"),
        other => panic!("expected CHECKPOINT_UNREPLAYABLE, got {other:?}"),
    }
    server_task.abort();
}

#[tokio::test]
async fn rewind_rebuild_uses_target_tree_agents_md_for_message_zero() {
    struct CaptureSvc {
        last_system_prompt: Arc<Mutex<Option<String>>>,
    }
    #[tonic::async_trait]
    impl ContinuationService for CaptureSvc {
        async fn get_capabilities(
            &self,
            _: Request<GetCapabilitiesRequest>,
        ) -> Result<Response<CapabilitiesResponse>, Status> {
            Ok(Response::new(CapabilitiesResponse {
                model_id: "mock-model".into(),
                max_model_len: 1000,
                max_concurrency: 4,
                strict_tools: true,
                speculative_grammar_delivery: true,
                ..Default::default()
            }))
        }
        async fn create_continuation(
            &self,
            req: Request<CreateContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            let sys = req
                .into_inner()
                .messages
                .first()
                .and_then(|m| {
                    m.parts.iter().find_map(|p| match &p.part {
                        Some(message_part::Part::Text(t)) => Some(t.clone()),
                        _ => None,
                    })
                });
            *self.last_system_prompt.lock().unwrap() = sys;
            Ok(Response::new(cont_info("cont-rebuilt", "", 100)))
        }
        async fn get_continuation(
            &self,
            _: Request<GetContinuationRequest>,
        ) -> Result<Response<ContinuationInfo>, Status> {
            Err(Status::not_found("evicted"))
        }
        async fn delete_continuation(
            &self,
            _: Request<DeleteContinuationRequest>,
        ) -> Result<Response<DeleteContinuationResponse>, Status> {
            Ok(Response::new(DeleteContinuationResponse {
                deleted: true,
                ..Default::default()
            }))
        }
        async fn append(
            &self,
            _: Request<Streaming<AppendRequest>>,
        ) -> Result<Response<AppendResponse>, Status> {
            unreachable!()
        }
        type SessionStream = ServerStream;
        async fn session(
            &self,
            _: Request<Streaming<SessionClientEvent>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            unreachable!()
        }
    }

    let captured = Arc::new(Mutex::new(None));
    let (_addr, client, server_task) = spawn_mock_service(CaptureSvc {
        last_system_prompt: captured.clone(),
    })
    .await;
    let repo = TempDir::new().unwrap();
    init_git_repo(repo.path());
    let agents_path = repo.path().join("AGENTS.md");
    std::fs::write(&agents_path, "rule set A\n").unwrap();
    let tree_a = crate::session_store::capture_git_tree_oid(repo.path()).unwrap();
    std::fs::write(&agents_path, "rule set B\n").unwrap();

    let store_dir = TempDir::new().unwrap();
    let mut cfg = HarnessConfig::new(repo.path().to_path_buf());
    cfg.session_store_dir = Some(store_dir.path().to_path_buf());
    cfg.load_agents_md = true;
    let mut session = AgentSession::connect_with_client(cfg, client)
        .await
        .unwrap();
    session.record.transcript_fallback = vec![StoredMessage {
        role: "user".into(),
        text: "turn-1".into(),
        reasoning: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
        tool_name: None,
        is_error: false,
        image_urls: Vec::new(),
    }];
    session.record.checkpoints = vec![TurnCheckpoint {
        turn_index: 1,
        continuation_id: "cont-evicted".into(),
        transcript_len: 1,
        git_tree_oid: Some(tree_a.clone()),
        summary: "turn-1".into(),
        created_unix_ms: 1,
        prefix_fingerprint: None,
    }];
    let (_, rev) = session
        .store
        .save_session_with_revision(&session.record)
        .unwrap();
    session.persisted_revision = Some(rev);

    session.rewind(Some(1)).await.unwrap();
    assert_eq!(std::fs::read_to_string(&agents_path).unwrap(), "rule set A\n");
    let sys = captured.lock().unwrap().clone().unwrap();
    assert!(
        sys.contains("rule set A") && !sys.contains("rule set B"),
        "expected message 0 to contain target tree AGENTS.md A, got: {sys}"
    );
    let expected_prompt = AgentSession::main_system_prompt_text_for_git_tree(
        &session.config,
        &session.capabilities,
        Some(&tree_a),
    );
    let expected_fp =
        AgentSession::prefix_fingerprint_with_prompt(&expected_prompt, &session.capabilities);
    assert_eq!(
        session.record.prefix_fingerprint.as_deref(),
        Some(expected_fp.as_str())
    );
    server_task.abort();
}
