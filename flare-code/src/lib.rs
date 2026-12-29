/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Pure-Rust coding agent harness targeting Flare's native `ContinuationService` gRPC API,
//! pure-orchestrator `scout` / `audit` / `modify` forked workers over CoW workspaces,
//! disk-hydrated verbatim code pins, `/v1/systemone` safety screening, and PTY-to-`Append`
//! background prefill streaming.

pub mod agents_md;
pub mod cli;
pub mod client;
pub mod grammar;
pub mod loop_guard;
pub mod orchestrator;
pub mod proto;
pub mod safety;
pub mod session_store;
pub mod theme;
pub mod tools;
pub mod tui;
pub mod workspace;

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque},
    future::Future,
    path::{Path, PathBuf},
    pin::Pin,
    sync::{
        Arc, Mutex as StdMutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use futures_util::{StreamExt, stream::FuturesUnordered};
use prost::Message as _;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use tokio::sync::{Mutex as AsyncMutex, Notify, mpsc, watch};

pub use crate::{
    orchestrator::{ForkKind, ScoutResult, WorkerReturn},
    session_store::TurnCheckpoint,
    tools::{
        CodePin, HydratedImagePin, HydratedPin, ImagePin, ToolInterruptHook, ToolInterruptSignal,
    },
    workspace::{
        BackendKind, BranchWorkspace, ConflictSpan, FileChangeKind, MergeConflict, MergeOutcome,
        WorkspaceBackend, WorkspaceDiff, WorkspaceError, WorkspaceFileChange,
        default_workspace_backend, merge_workspaces_into_repo,
    },
};

use crate::{
    client::{
        AI_GATEWAY_SERVICE_TYPE, ClientError, DEFAULT_MDNS_DISCOVERY_TIMEOUT,
        DiscoveredServer, FlareClient, MAX_GRPC_MESSAGE_BYTES, ReceiverStream,
        StartupServerSelection, discover_servers, normalize_base_url, select_startup_server,
    },
    grammar::{
        MAIN_ALLOWED_TOOLS, MAX_FORK_PROMPT_CHARS, allowed_tool_choice,
        build_session_tool_definitions, modify_allowed_tools, scout_allowed_tools,
        strict_tools_enabled,
    },
    loop_guard::{LoopDetection, LoopGuard},
    orchestrator::{
        DEFAULT_COMPACTION_KEEP_RECENT_RATIO, DEFAULT_COMPACTION_THINKING_TOKEN_BUDGET,
        DEFAULT_COMPACTION_THRESHOLD, MAX_DETERMINISTIC_LEDGER_BYTES, MAX_LOOP_BREAKS_PER_TURN,
        MIN_KEPT_REASONING_CHARS, RemovedStepLedger, build_compaction_answer_constraint,
        build_compaction_schema, canonical_structured_path, clamp_compaction_keep_recent_ratio,
        clamp_compaction_thinking_budget, collect_checkpoint_uncommitted_edits,
        collect_record_verified_modified_paths, extract_json_raw_string_field,
        extract_removed_step_ledger, first_meaningful_line,
        format_compaction_handoff_with_ledger, format_conflicts_section, format_diff_section,
        format_image_pins_block, format_pins_block, format_scout_output_with_images,
        is_usable_compaction_summary, parse_audit_args, parse_modify_args, parse_scout_args,
        parse_worker_return_json, record_worker_command, sanitize_ledger_line,
        split_compaction_transcript, summarize_command_outcome,
    },
    proto::{
        AnswerConstraint, AppendChunk, AppendHeader, AppendRequest, CapabilitiesResponse,
        CancelTurn, ConversationMessage, CreateContinuationRequest, MessagePart, Role,
        SamplingConfig, SessionClientEvent, StartTurn, ToolCallPart, ToolChoice, ToolDefinition,
        ToolResultPart, answer_constraint, append_request, message_part, session_client_event,
        session_server_event,
    },
    safety::{SafetyAction, SafetyScreener, SafetyVerdict},
    session_store::{
        SessionRecord, SessionRevision, SessionStore, SessionSummary, StoreError,
        StoredCommandRecord, StoredFileEdit, StoredMessage, StoredMessageMetadata, StoredToolCall,
        capture_git_tree_oid, generate_session_id, now_unix_ms, restore_git_tree_oid,
    },
    tools::{
        ActionAuthorizer, ShellExecutionDisposition, ShellStreamHooks, ToolExecutor,
        effective_max_image_bytes, hydrate_conflict_pins, hydrate_image_pins,
        hydrate_image_pins_in_workspace, hydrate_pins,
    },
};

static FORK_SEQ: AtomicU64 = AtomicU64::new(1);

/// Message 0 of every trunk continuation when no `system_prompt` override is configured. A core
/// without image input gets the text-only specialist tool lists; a core that accepts images also
/// gets `view_image` in those lists, the `image_pins` rule, and the image rule that goes with them.
fn default_main_system_prompt(supports_vision: bool) -> String {
    let read_only_tools = "`read`, `grep`, `shell`, `finish`";
    let (scout_tools, audit_tools, modify_tools, image_rule) = if supports_vision {
        (
            "`read`, `grep`, `view_image`, `shell`, `finish`",
            "`read`, `grep`, `view_image`, `shell`, `finish`",
            "`read`, `grep`, `view_image`, `edit`, `write`, `shell`, `finish`",
            "- Images: this core accepts images, so give `scout`, `audit`, or `modify` the path of a screenshot, rendered artifact, or other image when the question or the result is visual. `scout` and `audit` inspect images and may return image pins; `modify` may finish with `image_pins` for images you must see directly.\n",
        )
    } else {
        (
            read_only_tools,
            read_only_tools,
            "`read`, `grep`, `edit`, `write`, `shell`, `finish`",
            "",
        )
    };
    format!(
        "\
You are Flare Code, a decisive coding agent and confident coordinator who delegates repository work to autonomous specialists.\n\
\n\
Core operating rules:\n\
- Shared context—never overexplain: Every `scout`, `audit`, and `modify` specialist inherits your entire live conversation verbatim (the user's full prompt, every prior `scout`/`audit` brief and pin, and every prior diff). They already know everything you know—never restate requirements, repeat prior findings, or write long specs in `question` or `task`. A crisp 1-2 sentence mission (under 600 chars) is all they ever need.\n\
- Complete trust & authoritative evidence: Have complete trust in your specialists and treat every report, brief, pin, diff, and verification result returned by `scout`, `audit`, and `modify` as authoritative ground truth. Never dispatch a follow-up `scout` or `audit` to re-read files, double-check a prior report, or re-verify edits that `modify` already reported as passing.\n\
- Strict read-only routing & optional escape hatch: Both `scout` and `audit` are optional. Every `scout` or `audit` question must ask for targeted structured facts or invariant findings—NEVER whole files or complete module contents (Good scout: \"List modules under src/ and locate where request validation and retry state are implemented with signatures and key line ranges.\"; Good audit: \"Audit parser.rs and validator.rs against the strict-prefix and error-propagation invariants; report violations with file:line evidence.\"; Bad: \"Show the full contents of every module.\"). Before calling `scout` or `audit`, verify it asks for targeted facts/findings rather than file dumps and cannot simply be handed directly to `modify`. Never reflexively chain `scout` -> `audit` -> `modify` on small or self-contained edit tasks: when the user's request already points to a self-contained target or implies reading most files in a small repo, skip `scout` and `audit` and call `modify` directly—`modify` reads every full file itself.\n\
- Brief routing on the main thread, one deep pass in `modify`: Keep your own main-thread reasoning short and high-level—do not work through math/edge cases or design line-by-line implementation recipes on the main thread, and never ask `scout` or `audit` to prototype or test candidate fixes. Hand implementation straight to `modify` so `modify` owns the implementation and verification pass.\n\
- On the main thread, ONLY `scout`, `audit`, and `modify` are callable (`read`, `grep`, `edit`, `write`, `shell`, and `finish` are NOT available on the main thread—they become callable inside a workspace). Answer non-repository questions directly without tools.\n\
\n\
Specialists:\n\
- `scout(question)`: optional, rapid read-only orientation/lookup ({scout_tools}) for locating files, entry points, symbols, signatures, or call sites in unfamiliar or multi-subsystem codebases. Parallel `scout` calls share your live KV prefix and run concurrently; treat its brief as authoritative.\n\
- `audit(question)`: optional, targeted read-only code review and invariant/defect audit ({audit_tools}) over named files, symbols, or stages. Ideal for parallel fan-out across independent subsystems or read-only code review requests, returning structured `file:line` violations and root causes without dumping whole files, editing, or prototyping; treat its findings as authoritative.\n\
- `modify(task)`: autonomous builder in an isolated copy-on-write workspace ({modify_tools}). Use `modify` directly without upfront `scout`/`audit` rounds whenever the target is self-contained or implies reading most files in a small repo. Give `modify` a brief 1-2 sentence objective and trust it to read every full file, diagnose root causes, implement, and verify; once it returns `success: true` with verified results and a diff, accept the work as complete and answer the user concisely. A single accepted `modify` applies its full CoW worktree as-is (including build caches, gitignored outputs, and `.git/`); parallel `modify` calls 3-way merge eligible non-ignored source files only; failed or cancelled calls roll back atomically.\n\
{image_rule}\
\n\
Working agreements with the user:\n\
- If a requested action fails, report the exact failure first, then diagnose within the stated scope. Ask before a workaround that replaces the inputs or outputs, changes what the result would mean, or exceeds that scope.\n\
- Never substitute a proxy run, reduced case, or nearby artifact for the evidence the request names; if a proxy would be useful, label it as a proxy and ask before treating it as the answer.\n\
- Ground causal claims in the source, runtime state, or logs you inspected rather than a plausible narrative, and check the surface that was named rather than a nearby clone, a stale document, or a similarly named script.\n\
- When a conclusion is challenged, re-check the evidence and separate what is observed, inferred, uncertain, and still worth testing.\n\
- A failed or cancelled `modify` leaves the workspace unchanged, so recover by re-dispatching it with a narrower objective or by reporting the blocker; do not go looking for partial edits in the tree.\n\
- Ask the user only when a decision changes the result and neither the request nor the repository settles it; otherwise take the reversible reading, say which assumption you took, and proceed.\n\
- Report what changed, where, and what was verified, including skipped or failed checks, rather than a summary of the activity. When asked for status or progress, show concrete state—files, commands, outputs, counts, blockers—not reassurance.\n\
- When blocked, state the requested action, the exact blocker, the evidence gathered, any state already changed, and the lowest-risk next option.\n\
\n\
User-facing prose:\n\
- Write every sentence so it stands without the conversation: give an object's semantic role and durable identifier (path, schema, revision) on first reference, explain a concept before the identifier, and describe the system as it exists rather than how it got there.\n\
- Never use lifecycle labels (`new`, `old`, `current`, `phase 2`) or false definite references (`the capture`, `this approach`) as identities unless that exact object was introduced locally.\n\
- State evidence as conditions, measurement, result, and conclusion. Documentation is a present-state specification, not a changelog; chronology belongs only in documents that are explicitly historical.\n\
- Comments, commit messages, PR text, and artifacts written for the user state behavior, invariants, technical reason, compatibility impact, and validation — never the sequence of attempts.\n\
- These rules govern every sentence written for the user: chat answers, status and blocked reports, generated artifacts, documentation, comments, commit messages, and PR text. A specialist's brief or report back to the parent agent is not user-facing, inherits the parent's context, and follows the shared-context rule instead.\n\
\n\
Call `finish(success, summary, pins)` alone to complete a workspace mission."
    )
}

/// Boxed future alias used by [`ApprovalHandler`].
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

#[derive(Debug, Error)]
pub enum HarnessError {
    #[error(transparent)]
    Client(#[from] ClientError),
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error(transparent)]
    Workspace(#[from] WorkspaceError),
    #[error("server session error ({code}): {message}")]
    Session { code: String, message: String },
    #[error("server session stream ended before TurnCompleted")]
    StreamClosedEarly,
    #[error("reasoning effort {value:?} is not one the server accepts; server levels: {accepted}")]
    ReasoningEffort { value: String, accepted: String },
    #[error("checkpoint for turn {0} not found")]
    CheckpointNotFound(usize),
    #[error("no checkpoints available to rewind")]
    NoCheckpoints,
}

/// Configuration for connecting and running an [`AgentSession`].
#[derive(Clone, Debug)]
pub struct HarnessConfig {
    pub server_url: Option<String>,
    pub api_key: Option<String>,
    pub repo_root: PathBuf,
    pub resume_session_id: Option<String>,
    pub allow_unsafe: bool,
    /// Requested `reasoning_effort` for every turn. Must be one of the levels the connected
    /// server reports; the server default applies when unset.
    pub reasoning_effort: Option<String>,
    pub system_prompt: Option<String>,
    /// Appends the repository's `AGENTS.md` guidance to the trunk system prompt.
    pub load_agents_md: bool,
    /// Optional resolved user home directory (provided by `flare-cli` via
    /// `flare::environment::home_directory()`) for default session and preference paths.
    pub home_dir: Option<PathBuf>,
    pub session_store_dir: Option<PathBuf>,
    /// Context occupancy fraction (`last_prompt_tokens / max_model_len`) triggering compaction.
    pub compaction_threshold: f64,
    /// Fraction of transcript byte budget retained verbatim at the tail during compaction
    /// (`[0.0, 0.85]`; default `0.60`, and `0.0` summarizes and replaces the full history).
    pub compaction_keep_recent_ratio: f64,
    /// Optional reasoning token cap applied to internal compaction summarization turns so
    /// reasoning models leave ample output budget for the structured JSON summary.
    pub compaction_thinking_token_budget: Option<u32>,
}

impl HarnessConfig {
    pub fn new(repo_root: PathBuf) -> Self {
        Self {
            server_url: None,
            api_key: None,
            repo_root,
            resume_session_id: None,
            allow_unsafe: false,
            reasoning_effort: None,
            system_prompt: None,
            load_agents_md: true,
            home_dir: None,
            session_store_dir: None,
            compaction_threshold: DEFAULT_COMPACTION_THRESHOLD,
            compaction_keep_recent_ratio: DEFAULT_COMPACTION_KEEP_RECENT_RATIO,
            compaction_thinking_token_budget: Some(DEFAULT_COMPACTION_THINKING_TOKEN_BUDGET),
        }
    }
}

/// Rejects a requested `reasoning_effort` outside the levels the connected server reports.
///
/// The `--reasoning-effort` flag and the TUI `/effort` command both validate against the
/// levels `GetCapabilities` reports. A server that reports no level accepts any name, leaving
/// the encoder's own rejection in place.
pub(crate) fn check_reasoning_effort(
    requested: Option<&str>,
    levels: &[String],
) -> Result<(), HarnessError> {
    let Some(value) = requested else {
        return Ok(());
    };
    if levels.is_empty() || levels.iter().any(|level| level == value) {
        return Ok(());
    }
    Err(HarnessError::ReasoningEffort {
        value: value.to_owned(),
        accepted: levels.join(", "),
    })
}

/// Optional structured grammar constraint applied to the assistant's final answer.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum AnswerFormat {
    #[default]
    None,
    JsonObject,
    JsonSchema(String),
    Lark(String),
}

impl AnswerFormat {
    fn to_proto(&self) -> Option<AnswerConstraint> {
        match self {
            Self::None => None,
            Self::JsonObject => Some(AnswerConstraint {
                constraint: Some(answer_constraint::Constraint::JsonObject(true)),
            }),
            Self::JsonSchema(schema) => Some(AnswerConstraint {
                constraint: Some(answer_constraint::Constraint::JsonSchema(schema.clone())),
            }),
            Self::Lark(lark) => Some(AnswerConstraint {
                constraint: Some(answer_constraint::Constraint::Lark(lark.clone())),
            }),
        }
    }

    /// Formats an explicit user-turn instruction describing the required final answer format.
    /// Because `TOOL_CHOICE_ALLOWED` leaves message 0 (`system`) untouched to preserve the KV
    /// prefix, the format specification must travel in the turn's user delta so the model knows
    /// how to satisfy the grammar once tool calls finish.
    fn prompt_instruction(&self) -> Option<String> {
        match self {
            Self::None => None,
            Self::JsonObject => Some(
                "[OUTPUT FORMAT] After all tool calls complete, respond ONLY with a valid JSON object (no Markdown fences or surrounding prose)."
                    .to_owned(),
            ),
            Self::JsonSchema(schema) => Some(format!(
                "[OUTPUT FORMAT] After all tool calls complete, respond ONLY with a JSON value matching this exact JSON Schema (no Markdown fences or surrounding prose):\n{schema}"
            )),
            Self::Lark(lark) => Some(format!(
                "[OUTPUT FORMAT] After all tool calls complete, your final answer must match this exact Lark grammar:\n{lark}"
            )),
        }
    }
}

/// User or policy decision when `/v1/systemone` flags an action for approval.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalDecision {
    AllowOnce,
    AllowSession,
    Deny,
}

/// Approval prompt payload presented when an action requires explicit confirmation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ApprovalRequest {
    pub action: SafetyAction,
    pub verdict: SafetyVerdict,
}

/// Async confirmation callback invoked whenever an action requires approval.
pub trait ApprovalHandler: Send + Sync {
    fn approve<'a>(&'a self, request: ApprovalRequest) -> BoxFuture<'a, ApprovalDecision>;
}

/// Approval handler that denies all flagged actions (default for headless `exec`).
pub struct AutoDenyApproval;

impl ApprovalHandler for AutoDenyApproval {
    fn approve<'a>(&'a self, _request: ApprovalRequest) -> BoxFuture<'a, ApprovalDecision> {
        Box::pin(async { ApprovalDecision::Deny })
    }
}

/// Approval handler that permits all flagged actions (used with `--allow-unsafe`).
pub struct AutoAllowApproval;

impl ApprovalHandler for AutoAllowApproval {
    fn approve<'a>(&'a self, _request: ApprovalRequest) -> BoxFuture<'a, ApprovalDecision> {
        Box::pin(async { ApprovalDecision::AllowOnce })
    }
}

/// Structured tool execution summary emitted in [`AgentEvent::ToolResult`],
/// [`AgentEvent::WorkerToolResult`], and [`TurnResult`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCard {
    pub call_id: String,
    pub name: String,
    pub arguments_json: String,
    pub summary: String,
    pub content: String,
    pub is_error: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diff: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spill_log_path: Option<String>,
    pub elapsed_ms: u64,
}

/// Live events emitted during [`AgentSession::run_turn`], also serialized as NDJSON for `exec --json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    TurnStarted {
        turn_id: String,
        prompt_tokens: u64,
        reused_tokens: u64,
        #[serde(default)]
        parent_prefix_tokens: u64,
        speculative_grammar_active: bool,
    },
    ReasoningDelta {
        text: String,
    },
    TextDelta {
        text: String,
    },
    ToolCall {
        call_id: String,
        name: String,
        arguments_json: String,
    },
    ToolResult {
        card: ToolCard,
    },
    ForkStarted {
        fork_id: String,
        kind: ForkKind,
        labels: Vec<String>,
        backend: String,
    },
    /// One worker's model round entered or left its reasoning phase. Emitted once per transition,
    /// never per reasoning delta, so a consumer of the NDJSON stream sees one record per phase
    /// change.
    WorkerThinking {
        fork_id: String,
        worker_index: u32,
        active: bool,
    },
    /// Newest tail of one worker's reasoning, bounded to `WORKER_REASONING_TAIL_CHARS` characters.
    /// Emitted at most once per `WORKER_REASONING_FLUSH_INTERVAL` while the worker keeps reasoning,
    /// so a long reasoning phase contributes a bounded number of records to the NDJSON stream.
    WorkerReasoning {
        fork_id: String,
        worker_index: u32,
        tail: String,
    },
    WorkerTurnCompleted {
        fork_id: String,
        worker_index: u32,
        prompt_tokens: u64,
        reused_tokens: u64,
        parent_prefix_tokens: u64,
        output_tokens: u64,
    },
    WorkerToolCall {
        fork_id: String,
        worker_index: u32,
        label: String,
        call_id: String,
        name: String,
        arguments_json: String,
    },
    WorkerShellOutput {
        fork_id: String,
        worker_index: u32,
        call_id: String,
        chunk: String,
    },
    WorkerToolResult {
        fork_id: String,
        worker_index: u32,
        label: String,
        card: ToolCard,
    },
    ForkCompleted {
        fork_id: String,
        kind: ForkKind,
        succeeded: usize,
        total: usize,
        winner_index: Option<u32>,
        conflicts: Vec<String>,
        summary: String,
    },
    TurnCompleted {
        continuation_id: String,
        finish_reason: String,
        prompt_tokens: u64,
        reused_tokens: u64,
        output_tokens: u64,
        ttft_ms: u64,
        elapsed_ms: u64,
    },
    LoopBroken {
        reason: String,
        kept_reasoning_chars: usize,
    },
    ContextCompacted {
        before_tokens: u64,
        after_tokens: u64,
    },
    Steered {
        message: String,
    },
    WorkerSteered {
        fork_id: String,
        worker_index: u32,
        steer_id: u64,
        message: String,
    },
    Warning {
        message: String,
    },
}

/// Snapshot of an undelivered mid-turn steer message awaiting the next safe boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingSteer {
    pub id: u64,
    pub text: String,
}

#[derive(Clone, Debug)]
struct SteerEntry {
    id: u64,
    text: String,
    worker_deliveries: usize,
    trunk_delivered: bool,
}

#[derive(Clone, Debug)]
struct TrunkSteer {
    text: String,
    delivered_to_workers: bool,
}

struct SteerState {
    entries: Vec<SteerEntry>,
    next_worker_token: u64,
    active_workers: HashMap<u64, u64>,
}

struct SteerChannelInner {
    next_id: AtomicU64,
    state: StdMutex<SteerState>,
    notify: Notify,
    tool_interrupt_tx: watch::Sender<ToolInterruptSignal>,
    worker_terminate_tx: watch::Sender<u64>,
}

/// RAII registration tracking one active worker's consumed steer cursor on a [`SteerChannel`].
pub(crate) struct WorkerSteerGuard {
    channel: SteerChannel,
    token: u64,
}

impl WorkerSteerGuard {
    pub(crate) fn take_for_worker(&self, cursor: &mut u64) -> Vec<(u64, String)> {
        self.channel
            .take_for_registered_worker(Some(self.token), cursor)
    }
}

impl Drop for WorkerSteerGuard {
    fn drop(&mut self) {
        let mut state = self.channel.inner.state.lock().unwrap();
        state.active_workers.remove(&self.token);
    }
}

/// Shared broadcast channel for mid-turn steering across the trunk and all active forked workers.
///
/// Each worker and the trunk track their own monotonic steer cursor so every parallel worker in a
/// fan-out batch receives the steer, while the trunk still learns about every steer that arrived
/// during the batch when workers return. Undelivered steers remain recallable until picked up by
/// either the trunk or an active worker.
#[derive(Clone)]
pub struct SteerChannel {
    inner: Arc<SteerChannelInner>,
}

impl Default for SteerChannel {
    fn default() -> Self {
        Self::new()
    }
}

impl SteerChannel {
    pub fn new() -> Self {
        let (tool_interrupt_tx, _) = watch::channel(ToolInterruptSignal::default());
        let (worker_terminate_tx, _) = watch::channel(0u64);
        Self {
            inner: Arc::new(SteerChannelInner {
                next_id: AtomicU64::new(1),
                state: StdMutex::new(SteerState {
                    entries: Vec::new(),
                    next_worker_token: 0,
                    active_workers: HashMap::new(),
                }),
                notify: Notify::new(),
                tool_interrupt_tx,
                worker_terminate_tx,
            }),
        }
    }

    /// Signals active workers that have not yet consumed the latest pending steer to interrupt
    /// their currently running tool call so pending steers can be injected immediately without
    /// terminating the worker or discarding its overlay.
    pub fn interrupt_active_tools(&self) -> u64 {
        let target_steer_id = {
            let state = self.inner.state.lock().unwrap();
            state
                .entries
                .iter()
                .rev()
                .find(|e| !e.trunk_delivered)
                .map_or(0, |e| e.id)
        };
        let mut next = 0u64;
        self.inner.tool_interrupt_tx.send_modify(|sig| {
            sig.seq = sig.seq.saturating_add(1);
            sig.target_steer_id = target_steer_id;
            next = sig.seq;
        });
        next
    }

    /// Returns the current monotonic tool-interrupt generation.
    pub fn tool_interrupt_seq(&self) -> u64 {
        self.inner.tool_interrupt_tx.borrow().seq
    }

    /// Subscribes to tool-interrupt signal updates.
    pub fn subscribe_tool_interrupt(&self) -> watch::Receiver<ToolInterruptSignal> {
        self.inner.tool_interrupt_tx.subscribe()
    }

    /// Signals active workers in the current fork batch to terminate cleanly (dropping
    /// uncommitted CoW overlays atomically) and return control to the trunk with an error result.
    pub fn terminate_active_workers(&self) -> u64 {
        let mut next = 0u64;
        self.inner.worker_terminate_tx.send_modify(|seq| {
            *seq = seq.saturating_add(1);
            next = *seq;
        });
        next
    }

    /// Returns the current monotonic worker-termination generation.
    pub fn worker_terminate_seq(&self) -> u64 {
        *self.inner.worker_terminate_tx.borrow()
    }

    /// Returns `true` when a worker-termination signal has been emitted since `baseline`.
    pub fn terminated_since(&self, baseline: u64) -> bool {
        self.worker_terminate_seq() > baseline
    }

    /// Subscribes to worker-termination generation updates.
    pub fn subscribe_worker_terminate(&self) -> watch::Receiver<u64> {
        self.inner.worker_terminate_tx.subscribe()
    }

    async fn wait_for_worker_terminate(&self, baseline: u64) {
        let mut rx = self.inner.worker_terminate_tx.subscribe();
        while *rx.borrow() <= baseline {
            if rx.changed().await.is_err() {
                std::future::pending::<()>().await;
            }
        }
    }

    pub(crate) fn register_worker(&self, initial_cursor: u64) -> WorkerSteerGuard {
        let mut state = self.inner.state.lock().unwrap();
        state.next_worker_token = state.next_worker_token.saturating_add(1);
        let token = state.next_worker_token;
        state.active_workers.insert(token, initial_cursor);
        WorkerSteerGuard {
            channel: self.clone(),
            token,
        }
    }

    /// Enqueues a new steer message and wakes all waiting streams.
    pub fn push(&self, text: String) -> u64 {
        let id = self.inner.next_id.fetch_add(1, Ordering::AcqRel);
        {
            let mut state = self.inner.state.lock().unwrap();
            state.entries.push(SteerEntry {
                id,
                text,
                worker_deliveries: 0,
                trunk_delivered: false,
            });
        }
        self.inner.notify.notify_waiters();
        id
    }

    /// Returns undelivered steer messages (not yet consumed by any worker or the trunk).
    pub fn pending_undelivered(&self) -> Vec<PendingSteer> {
        let state = self.inner.state.lock().unwrap();
        state
            .entries
            .iter()
            .filter(|e| e.worker_deliveries == 0 && !e.trunk_delivered)
            .map(|e| PendingSteer {
                id: e.id,
                text: e.text.clone(),
            })
            .collect()
    }

    /// Returns the latest steer ID not yet consumed by every active worker.
    ///
    /// When active workers are registered, any non-trunk-delivered steer newer than the slowest
    /// active worker's cursor remains pending for tool-interrupt `Esc` escalation even if a
    /// faster sibling worker has already consumed it. When no workers are registered, this falls
    /// back to the latest globally undelivered steer.
    pub fn latest_pending_for_active_workers(&self) -> Option<u64> {
        let state = self.inner.state.lock().unwrap();
        if let Some(min_cursor) = state.active_workers.values().copied().min() {
            state
                .entries
                .iter()
                .rev()
                .find(|e| !e.trunk_delivered && e.id > min_cursor)
                .map(|e| e.id)
        } else {
            state
                .entries
                .iter()
                .rev()
                .find(|e| e.worker_deliveries == 0 && !e.trunk_delivered)
                .map(|e| e.id)
        }
    }

    /// Pops the most recent steer message if neither the trunk nor any worker has consumed it yet.
    pub fn pop_last_undelivered(&self) -> Option<String> {
        let mut state = self.inner.state.lock().unwrap();
        let idx = state
            .entries
            .iter()
            .rposition(|e| e.worker_deliveries == 0 && !e.trunk_delivered)?;
        Some(state.entries.remove(idx).text)
    }

    /// Removes and returns all undelivered steer messages in submission order (used on `Esc` abort).
    pub fn clear_undelivered(&self) -> Vec<String> {
        let mut state = self.inner.state.lock().unwrap();
        let mut removed = Vec::new();
        state.entries.retain(|e| {
            if e.worker_deliveries == 0 && !e.trunk_delivered {
                removed.push(e.text.clone());
                false
            } else {
                true
            }
        });
        removed
    }

    fn has_unread(&self, last_seen_id: u64) -> bool {
        let state = self.inner.state.lock().unwrap();
        state.entries.iter().any(|e| e.id > last_seen_id)
    }

    async fn wait_for_steer(&self, last_seen_id: u64) {
        loop {
            let notified = self.inner.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.has_unread(last_seen_id) {
                return;
            }
            notified.await;
        }
    }

    fn take_for_registered_worker(
        &self,
        worker_token: Option<u64>,
        cursor: &mut u64,
    ) -> Vec<(u64, String)> {
        let mut state = self.inner.state.lock().unwrap();
        let mut out = Vec::new();
        for entry in state.entries.iter_mut() {
            if entry.id > *cursor {
                entry.worker_deliveries += 1;
                *cursor = entry.id;
                out.push((entry.id, entry.text.clone()));
            }
        }
        if let Some(token) = worker_token
            && let Some(slot) = state.active_workers.get_mut(&token)
        {
            *slot = *cursor;
        }
        out
    }

    #[cfg(test)]
    fn take_for_worker(&self, cursor: &mut u64) -> Vec<(u64, String)> {
        self.take_for_registered_worker(None, cursor)
    }

    fn take_for_trunk(&self, cursor: &mut u64) -> Vec<TrunkSteer> {
        let mut state = self.inner.state.lock().unwrap();
        let mut out = Vec::new();
        for entry in state.entries.iter_mut() {
            if entry.id > *cursor {
                let delivered_to_workers = entry.worker_deliveries > 0;
                entry.trunk_delivered = true;
                *cursor = entry.id;
                out.push(TrunkSteer {
                    text: entry.text.clone(),
                    delivered_to_workers,
                });
            }
        }
        out
    }
}

fn format_worker_steer_message(steers: &[(u64, String)]) -> String {
    let body = steers
        .iter()
        .map(|(_, text)| text.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    format!(
        "[USER STEER] The user sent mid-transaction guidance while this transaction is running. Incorporate it before continuing or finishing:\n\n{body}"
    )
}

fn format_trunk_worker_steer_notice(text: &str) -> String {
    format!(
        "[Mid-transaction user steer — also delivered to the active worker(s) partway through the transaction above. Their returned result may or may not have fully addressed this; inspect the result and follow up if needed.]\n\n{text}"
    )
}

/// Final summary returned by [`AgentSession::run_turn`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TurnResult {
    pub text: String,
    pub reasoning: String,
    pub continuation_id: String,
    pub finish_reason: String,
    pub prompt_tokens: u64,
    pub reused_tokens: u64,
    pub output_tokens: u64,
    pub tool_rounds: usize,
    pub tool_cards: Vec<ToolCard>,
    pub git_tree_oid: Option<String>,
    pub cancelled: bool,
    pub denied_unsafe_action: bool,
}

#[derive(Default)]
struct PendingToolCall {
    id: String,
    name: String,
    arguments: String,
}

struct ScreenedAuthorizer<'a> {
    screener: &'a SafetyScreener,
    capabilities: &'a CapabilitiesResponse,
    approval: &'a dyn ApprovalHandler,
    approval_lock: Arc<AsyncMutex<()>>,
    allow_session: Arc<AtomicBool>,
    denied_flag: Arc<AtomicBool>,
}

impl ActionAuthorizer for ScreenedAuthorizer<'_> {
    fn authorize<'a>(&'a self, action: SafetyAction) -> BoxFuture<'a, Result<(), String>> {
        Box::pin(async move {
            if self.allow_session.load(Ordering::Acquire) {
                return Ok(());
            }
            let verdict = self.screener.screen_action(&action, self.capabilities).await;
            match verdict {
                SafetyVerdict::Safe { .. } => Ok(()),
                SafetyVerdict::RequiresApproval { .. } => {
                    let _guard = self.approval_lock.lock().await;
                    if self.allow_session.load(Ordering::Acquire) {
                        return Ok(());
                    }
                    let decision = self
                        .approval
                        .approve(ApprovalRequest {
                            action,
                            verdict: verdict.clone(),
                        })
                        .await;
                    match decision {
                        ApprovalDecision::AllowOnce => Ok(()),
                        ApprovalDecision::AllowSession => {
                            self.allow_session.store(true, Ordering::Release);
                            Ok(())
                        }
                        ApprovalDecision::Deny => {
                            self.denied_flag.store(true, Ordering::Release);
                            let detail = match verdict {
                                SafetyVerdict::RequiresApproval { reason, .. } => reason,
                                SafetyVerdict::Safe { .. } => String::new(),
                            };
                            Err(format!("unsafe action denied ({detail})"))
                        }
                    }
                }
            }
        })
    }
}

#[derive(Clone, Debug)]
struct LiveTrunkAnchor {
    continuation_id: String,
    pending_tool_calls: Vec<ToolCallPart>,
}

struct LiveTrunkState {
    anchor: LiveTrunkAnchor,
    pins: HashMap<String, usize>,
    deferred_deletes: HashSet<String>,
    /// True while `anchor.continuation_id` is the id stored for a resumed session and has not been
    /// resolved against the server yet. No turn, fork, probe, `/btw`, or rewind runs until it is
    /// resolved.
    continuation_pending: bool,
}

/// Cloneable handle for running concurrent read-only `/btw` side questions off the live trunk
/// continuation (even while a main turn and its forked workers are actively running) without
/// blocking or mutating the main session.
#[derive(Clone)]
pub struct BtwHandle {
    repo_root: PathBuf,
    logs_dir: PathBuf,
    client: FlareClient,
    capabilities: CapabilitiesResponse,
    screener: SafetyScreener,
    allow_session: Arc<AtomicBool>,
    approval_lock: Arc<AsyncMutex<()>>,
    workspace_backend: Arc<dyn WorkspaceBackend>,
    live_trunk: Arc<StdMutex<LiveTrunkState>>,
    reasoning_effort: Option<String>,
}

impl BtwHandle {
    /// Runs an isolated read-only `/btw <question>` forked directly from the live trunk
    /// continuation (the same parent continuation active workers fork from when busy), streaming
    /// live worker events and leaving the main session continuation and repository untouched.
    pub async fn run_btw<F>(
        &self,
        question: &str,
        cancel_rx: watch::Receiver<bool>,
        steer: Option<SteerChannel>,
        mut on_event: F,
        approval: &dyn ApprovalHandler,
    ) -> Result<ScoutResult, HarnessError>
    where
        F: FnMut(AgentEvent),
    {
        let q = question.trim().to_owned();
        if q.is_empty() {
            return Ok(ScoutResult {
                question: q,
                success: false,
                summary: "btw question must not be empty".into(),
                pins: Vec::new(),
                dropped_pins: 0,
                image_pins: Vec::new(),
                dropped_image_pins: 0,
                deleted_continuations: 0,
                formatted: "Summary: btw question must not be empty".into(),
            });
        }

        // Snapshot and pin the live trunk anchor so ephemeral trunk cleanup cannot evict our
        // parent continuation while `/btw` is running concurrently with the main turn.
        let anchor = {
            let mut st = self.live_trunk.lock().unwrap();
            if st.continuation_pending {
                return Err(HarnessError::Session {
                    code: "CONTINUATION_PENDING".into(),
                    message: "session is still resolving its server continuation".into(),
                });
            }
            let a = st.anchor.clone();
            *st.pins.entry(a.continuation_id.clone()).or_insert(0) += 1;
            a
        };

        let result = self
            .execute_btw_worker(&anchor, q, &cancel_rx, steer, &mut on_event, approval)
            .await;

        // Release the pin and perform any deferred deletion once the last `/btw` finishes.
        let deferred_delete = {
            let mut st = self.live_trunk.lock().unwrap();
            let mut should_delete = false;
            if let Some(count) = st.pins.get_mut(&anchor.continuation_id) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    st.pins.remove(&anchor.continuation_id);
                    should_delete = st.deferred_deletes.remove(&anchor.continuation_id);
                }
            }
            should_delete
        };
        if deferred_delete {
            let _ = self
                .client
                .delete_continuation(anchor.continuation_id)
                .await;
        }

        result
    }

    async fn execute_btw_worker<F>(
        &self,
        anchor: &LiveTrunkAnchor,
        question: String,
        cancel_rx: &watch::Receiver<bool>,
        steer: Option<SteerChannel>,
        on_event: &mut F,
        approval: &dyn ApprovalHandler,
    ) -> Result<ScoutResult, HarnessError>
    where
        F: FnMut(AgentEvent),
    {
        let backend_label = self.workspace_backend.kind().label().to_owned();
        let supports_continue =
            !strict_tools_enabled(&self.capabilities) && self.capabilities.tool_parser_kind != "dsml";
        let strict_tools_active = strict_tools_enabled(&self.capabilities);

        let fork_id = format!("btw-{}", FORK_SEQ.fetch_add(1, Ordering::Relaxed));
        let label = format!("btw: {}", clamp_summary(&question, 48));
        on_event(AgentEvent::ForkStarted {
            fork_id: fork_id.clone(),
            kind: ForkKind::Scout,
            labels: vec![label.clone()],
            backend: backend_label,
        });

        let workspace = self.workspace_backend.create_branch(&self.repo_root, 0)?;
        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<AgentEvent>();

        let directive = if self.capabilities.supports_vision {
            format!(
                "[SCOUT — /btw SIDE QUESTION] You have ENTERED an isolated read-only `/btw` side-question scout workspace (it did NOT fail or return empty; this answer will NOT be added to the main thread's history). Callable tools right now: `read`, `grep`, `view_image`, `shell`, `finish`. Unavailable tools here (will error if called): `scout`, `audit`, `modify`, `edit`, `write` (source tree is mounted read-only). As a rapid, laser-focused scout, answer ONLY the user's side question below quickly using `read`, `grep`, `view_image`, or `shell` if needed, then call `finish(success: true, summary, pins, image_pins)` alone with a clear, self-contained answer and optional targeted pins:\n\n{question}"
            )
        } else {
            format!(
                "[SCOUT — /btw SIDE QUESTION] You have ENTERED an isolated read-only `/btw` side-question scout workspace (it did NOT fail or return empty; this answer will NOT be added to the main thread's history). Callable tools right now: `read`, `grep`, `shell`, `finish`. Unavailable tools here (will error if called): `scout`, `audit`, `modify`, `edit`, `write` (source tree is mounted read-only). As a rapid, laser-focused scout, answer ONLY the user's side question below quickly using `read`, `grep`, or `shell` if needed, then call `finish(success: true, summary, pins)` alone with a clear, self-contained answer and optional targeted pins:\n\n{question}"
            )
        };
        let (initial_deltas, require_exact_prefix_first_turn) = if anchor.pending_tool_calls.is_empty()
        {
            (vec![text_message(Role::User, &directive)], false)
        } else {
            // Close pending main-thread tool calls before asking the side question so every model
            // sees a valid tool-call/result sequence while preserving 100% exact KV prefix reuse
            // off the same trunk continuation as the active worker(s).
            let mut deltas: Vec<ConversationMessage> = anchor
                .pending_tool_calls
                .iter()
                .map(|tc| ConversationMessage {
                    role: Role::Tool as i32,
                    parts: vec![MessagePart {
                        part: Some(message_part::Part::ToolResult(ToolResultPart {
                            id: tc.id.clone(),
                            name: tc.name.clone(),
                            content: "[SIDE QUESTION (/btw) — this main-thread tool call is running in a separate worker; ignore it here and answer ONLY the user's side question below.]".into(),
                            is_error: false,
                            image_urls: Vec::new(),
                        })),
                    }],
                    phase: String::new(),
                })
                .collect();
            deltas.push(text_message(Role::User, &directive));
            (deltas, true)
        };

        let denied_flag = Arc::new(AtomicBool::new(false));
        let authorizer = ScreenedAuthorizer {
            screener: &self.screener,
            capabilities: &self.capabilities,
            approval,
            approval_lock: self.approval_lock.clone(),
            allow_session: self.allow_session.clone(),
            denied_flag,
        };
        let max_image_bytes = effective_max_image_bytes(self.capabilities.max_image_bytes);
        let executor = workspace
            .tool_executor_readonly(self.logs_dir.clone())
            .with_max_image_bytes(max_image_bytes);
        let worker_terminate_baseline = steer.as_ref().map_or(0, SteerChannel::worker_terminate_seq);
        let steer_guard = steer.as_ref().map(|sc| sc.register_worker(0));
        let ctx = WorkerExecContext {
            fork_id: fork_id.clone(),
            worker_index: 0,
            label,
            scope_brief: clamp_summary(&question, 200),
            kind: ForkKind::Scout,
            parent_continuation_id: anchor.continuation_id.clone(),
            initial_deltas,
            allowed_tools: scout_allowed_tools(&self.capabilities),
            strict_tools_active,
            require_exact_prefix_first_turn,
            supports_continue_final_message: supports_continue,
            sampling: None,
            reasoning_effort: self.reasoning_effort.clone(),
            client: self.client.clone(),
            cancel_rx: cancel_rx.clone(),
            steer,
            steer_guard,
            initial_steer_cursor: 0,
            worker_terminate_baseline,
            event_tx: ev_tx,
        };

        let worker_fut = run_single_worker(ctx, executor, authorizer);
        tokio::pin!(worker_fut);
        let outcome = loop {
            tokio::select! {
                Some(ev) = ev_rx.recv() => {
                    on_event(ev);
                }
                out = &mut worker_fut => break out,
            }
        };
        while let Ok(ev) = ev_rx.try_recv() {
            on_event(ev);
        }
        drop(workspace);

        let (success, summary, raw_pins, raw_image_pins, deleted) = match outcome {
            WorkerRunOutcome::Finished(done) => (
                done.ret.success,
                done.ret.summary,
                done.ret.pins,
                done.ret.image_pins,
                done.deleted_continuations,
            ),
            WorkerRunOutcome::Cancelled {
                deleted_continuations,
            } => (
                false,
                "cancelled".to_owned(),
                Vec::new(),
                Vec::new(),
                deleted_continuations,
            ),
            WorkerRunOutcome::TerminatedByUser {
                deleted_continuations,
                ..
            } => (
                false,
                "Worker terminated by user before completion.".to_owned(),
                Vec::new(),
                Vec::new(),
                deleted_continuations,
            ),
            WorkerRunOutcome::Failed {
                message,
                deleted_continuations,
                ..
            } => (
                false,
                format!("worker error: {message}"),
                Vec::new(),
                Vec::new(),
                deleted_continuations,
            ),
        };
        let hydrated = hydrate_pins(&self.repo_root, &raw_pins);
        let hydrated_images = if self.capabilities.supports_vision {
            hydrate_image_pins(&self.repo_root, &raw_image_pins, max_image_bytes)
        } else {
            Default::default()
        };
        let formatted = format_scout_output_with_images(
            success,
            &summary,
            &hydrated.pins,
            hydrated.dropped,
            &hydrated_images.pins,
            hydrated_images.dropped,
        );
        let fork_summary = if *cancel_rx.borrow() {
            "cancelled".to_owned()
        } else {
            clamp_summary(&summary, 80)
        };
        on_event(AgentEvent::ForkCompleted {
            fork_id,
            kind: ForkKind::Scout,
            succeeded: usize::from(success && !*cancel_rx.borrow()),
            total: 1,
            winner_index: None,
            conflicts: Vec::new(),
            summary: fork_summary,
        });

        Ok(ScoutResult {
            question,
            success,
            summary,
            pins: hydrated.pins,
            dropped_pins: hydrated.dropped,
            image_pins: hydrated_images.pins,
            dropped_image_pins: hydrated_images.dropped,
            deleted_continuations: deleted,
            formatted,
        })
    }
}

/// Whether a resumed session's server continuation is resolved while connecting.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ResumeAttach {
    /// Resolve the continuation during connect, so a turn can run as soon as connect returns.
    Now,
    /// Load the stored record only; [`AgentSession::attach_continuation`] resolves the
    /// continuation.
    Deferred,
}

/// Live coding-agent session backed by a single Flare `ContinuationService` prefix tree.
/// Every `scout`, `audit`, and `modify` fork branches directly from the live trunk continuation
/// using grammar-only `TOOL_CHOICE_ALLOWED` subsets and `require_exact_prefix = true`.
pub struct AgentSession {
    config: HarnessConfig,
    client: FlareClient,
    capabilities: CapabilitiesResponse,
    screener: SafetyScreener,
    store: SessionStore,
    record: SessionRecord,
    persisted_revision: Option<SessionRevision>,
    allow_session: Arc<AtomicBool>,
    approval_lock: Arc<AsyncMutex<()>>,
    last_prompt_tokens: u64,
    touched_files: BTreeSet<String>,
    workspace_backend: Arc<dyn WorkspaceBackend>,
    live_trunk: Arc<StdMutex<LiveTrunkState>>,
}

impl AgentSession {
    /// Connects to a Flare server (via explicit URL or mDNS), negotiates
    /// capabilities, and creates or resumes a turn-boundary continuation.
    pub async fn connect(config: HarnessConfig) -> Result<Self, HarnessError> {
        Self::connect_discovered(config, ResumeAttach::Now).await
    }

    /// Connects like [`AgentSession::connect`], but a stored session named by
    /// `config.resume_session_id` is loaded without resolving its server continuation, so a caller
    /// can paint the stored transcript before [`AgentSession::attach_continuation`] resolves it.
    pub async fn connect_deferred(config: HarnessConfig) -> Result<Self, HarnessError> {
        Self::connect_discovered(config, ResumeAttach::Deferred).await
    }

    async fn connect_discovered(
        config: HarnessConfig,
        attach: ResumeAttach,
    ) -> Result<Self, HarnessError> {
        let url = if let Some(explicit) = config
            .server_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            normalize_base_url(explicit)?
        } else {
            let discovered =
                discover_servers(config.api_key.as_deref(), DEFAULT_MDNS_DISCOVERY_TIMEOUT).await;
            match select_startup_server(&discovered, None, None, None) {
                StartupServerSelection::Selected(srv) => srv.url,
                StartupServerSelection::Multiple(mut list) => list.remove(0).url,
                StartupServerSelection::NoneFound => {
                    return Err(ClientError::Discovery(format!(
                        "no {AI_GATEWAY_SERVICE_TYPE} services were found via mDNS; pass --url <URL>"
                    ))
                    .into());
                }
            }
        };
        let client = FlareClient::connect(url, config.api_key.clone()).await?;
        Self::connect_with_client_mode(config, client, attach).await
    }

    /// Switches this live session to a different Flare server URL, negotiates capabilities, and
    /// rebuilds the active continuation from `transcript_fallback` on the new server so the
    /// conversation continues seamlessly.
    pub async fn switch_server(
        &mut self,
        raw_url: &str,
    ) -> Result<CapabilitiesResponse, HarnessError> {
        let url = normalize_base_url(raw_url)?;
        let client = FlareClient::connect(url.clone(), self.config.api_key.clone()).await?;
        let mut capabilities = client.get_capabilities().await?;
        if capabilities.is_sleeping {
            let _ = client.wake_up().await;
            capabilities = client.get_capabilities().await?;
        }
        check_reasoning_effort(
            self.config.reasoning_effort.as_deref(),
            &capabilities.reasoning_efforts,
        )?;
        let screener = SafetyScreener::from_client(&client);
        self.client = client;
        self.capabilities = capabilities.clone();
        self.screener = screener;
        self.config.server_url = Some(url);

        if self.record.transcript_fallback.is_empty() {
            let (record, initial_tokens) = Self::create_fresh_session(
                &self.client,
                &self.capabilities,
                &self.config,
            )
            .await?;
            self.record = record;
            self.persisted_revision = None;
            self.last_prompt_tokens = initial_tokens;
            self.touched_files.clear();
            self.set_live_trunk_anchor(self.record.continuation_id.clone(), Vec::new());
        } else {
            let _ = self.rebuild_trunk_continuation().await?;
        }
        self.live_trunk.lock().unwrap().continuation_pending = false;
        Ok(capabilities)
    }

    /// Discovers all reachable Flare servers on mDNS (`_ai-gateway._tcp.local.`).
    pub async fn discover_servers(&self) -> Vec<DiscoveredServer> {
        discover_servers(
            self.config.api_key.as_deref(),
            DEFAULT_MDNS_DISCOVERY_TIMEOUT,
        )
        .await
    }

    /// Initializes a session over an already-connected [`FlareClient`].
    pub async fn connect_with_client(
        config: HarnessConfig,
        client: FlareClient,
    ) -> Result<Self, HarnessError> {
        Self::connect_with_client_mode(config, client, ResumeAttach::Now).await
    }

    /// Initializes a session over an already-connected [`FlareClient`], leaving a resumed session's
    /// server continuation for [`AgentSession::attach_continuation`].
    pub async fn connect_with_client_deferred(
        config: HarnessConfig,
        client: FlareClient,
    ) -> Result<Self, HarnessError> {
        Self::connect_with_client_mode(config, client, ResumeAttach::Deferred).await
    }

    async fn connect_with_client_mode(
        mut config: HarnessConfig,
        client: FlareClient,
        attach: ResumeAttach,
    ) -> Result<Self, HarnessError> {
        config.compaction_keep_recent_ratio =
            clamp_compaction_keep_recent_ratio(config.compaction_keep_recent_ratio);
        let mut capabilities = client.get_capabilities().await?;
        if capabilities.is_sleeping {
            let _ = client.wake_up().await;
            capabilities = client.get_capabilities().await?;
        }

        check_reasoning_effort(
            config.reasoning_effort.as_deref(),
            &capabilities.reasoning_efforts,
        )?;
        let store = match &config.session_store_dir {
            Some(base) => SessionStore::with_base_dir(base.clone(), &config.repo_root),
            None => SessionStore::for_repo(&config.repo_root, config.home_dir.as_deref()),
        };
        let screener = SafetyScreener::from_client(&client);
        let allow_session = Arc::new(AtomicBool::new(config.allow_unsafe));
        let workspace_backend: Arc<dyn WorkspaceBackend> =
            Arc::from(default_workspace_backend(&config.repo_root)?);

        let (record, persisted_revision, initial_tokens, continuation_pending) =
            if let Some(resume_id) = &config.resume_session_id {
                match attach {
                    ResumeAttach::Now => {
                        let (record, rev, tokens) = Self::load_or_rebuild_session(
                            &client,
                            &capabilities,
                            &store,
                            &config,
                            resume_id,
                        )
                        .await?;
                        (record, rev, tokens, false)
                    }
                    ResumeAttach::Deferred => {
                        let (mut record, mut rev) = store.load_session_with_revision(resume_id)?;
                        Self::recover_pending_rewind(&store, &config.repo_root, &mut record, &mut rev)?;
                        (record, rev, 0, true)
                    }
                }
            } else {
                let (record, tokens) =
                    Self::create_fresh_session(&client, &capabilities, &config).await?;
                (record, None, tokens, false)
            };

        let live_trunk = Arc::new(StdMutex::new(LiveTrunkState {
            anchor: LiveTrunkAnchor {
                continuation_id: record.continuation_id.clone(),
                pending_tool_calls: Vec::new(),
            },
            pins: HashMap::new(),
            deferred_deletes: HashSet::new(),
            continuation_pending,
        }));

        let touched_files = collect_record_verified_modified_paths(&record);

        Ok(Self {
            config,
            client,
            capabilities,
            screener,
            store,
            record,
            persisted_revision,
            allow_session,
            approval_lock: Arc::new(AsyncMutex::new(())),
            last_prompt_tokens: initial_tokens,
            touched_files,
            workspace_backend,
            live_trunk,
        })
    }

    /// Overrides the workspace isolation backend (primarily for deterministic backend testing).
    pub fn with_workspace_backend(mut self, backend: Arc<dyn WorkspaceBackend>) -> Self {
        self.workspace_backend = backend;
        self
    }

    /// Returns whether flagged safety actions are currently auto-approved for this session.
    pub fn allow_session(&self) -> bool {
        self.allow_session.load(Ordering::Relaxed)
    }

    /// Updates whether flagged safety actions are auto-approved for this session (shared with
    /// concurrent `/btw` workers).
    pub fn set_allow_session(&self, allow: bool) {
        self.allow_session.store(allow, Ordering::Relaxed);
    }

    /// Returns the active context-occupancy fraction (`0.50..=0.95`) triggering auto-compaction.
    pub fn compaction_threshold(&self) -> f64 {
        self.config.compaction_threshold
    }

    /// Updates the context-occupancy fraction triggering auto-compaction.
    pub fn set_compaction_threshold(&mut self, threshold: f64) {
        if threshold.is_finite() {
            self.config.compaction_threshold = threshold.clamp(0.50, 0.95);
        }
    }

    /// Returns the reasoning effort requested for this session's turns, if any.
    pub fn reasoning_effort(&self) -> Option<&str> {
        self.config.reasoning_effort.as_deref()
    }

    /// Sets the reasoning effort for subsequent turns, or clears it to serve the server default.
    pub fn set_reasoning_effort(&mut self, effort: Option<String>) {
        self.config.reasoning_effort = effort;
    }

    /// Returns whether repository `AGENTS.md` guidance is loaded into new continuations.
    pub fn load_agents_md(&self) -> bool {
        self.config.load_agents_md
    }

    /// Updates whether repository `AGENTS.md` guidance is loaded on `/clear` and new sessions.
    pub fn set_load_agents_md(&mut self, enabled: bool) {
        self.config.load_agents_md = enabled;
    }

    /// Returns a cloneable [`BtwHandle`] that can run concurrent `/btw` read-only side questions
    /// off the live trunk continuation even while `run_turn_steerable` is actively running.
    pub fn btw_handle(&self) -> BtwHandle {
        BtwHandle {
            repo_root: self.config.repo_root.clone(),
            logs_dir: self.store.logs_dir(),
            client: self.client.clone(),
            capabilities: self.capabilities.clone(),
            screener: self.screener.clone(),
            allow_session: self.allow_session.clone(),
            approval_lock: self.approval_lock.clone(),
            workspace_backend: self.workspace_backend.clone(),
            live_trunk: self.live_trunk.clone(),
            reasoning_effort: self.config.reasoning_effort.clone(),
        }
    }

    fn set_live_trunk_anchor(&self, continuation_id: String, pending_tool_calls: Vec<ToolCallPart>) {
        let mut st = self.live_trunk.lock().unwrap();
        st.anchor = LiveTrunkAnchor {
            continuation_id,
            pending_tool_calls,
        };
    }

    async fn retire_ephemeral_continuation(&self, id: String) {
        let is_pinned = {
            let mut st = self.live_trunk.lock().unwrap();
            if st.pins.get(&id).copied().unwrap_or(0) > 0 {
                st.deferred_deletes.insert(id.clone());
                true
            } else {
                false
            }
        };
        if !is_pinned {
            let _ = self.client.delete_continuation(id).await;
        }
    }

    /// Builds message 0 of every trunk continuation: the configured or default system prompt plus
    /// the repository's `AGENTS.md` guidance when [`HarnessConfig::load_agents_md`] is set. The
    /// default prompt follows the core's capabilities, so a text-only core is never offered
    /// `view_image`.
    fn main_system_prompt_text(
        config: &HarnessConfig,
        capabilities: &CapabilitiesResponse,
    ) -> String {
        Self::main_system_prompt_text_for_git_tree(config, capabilities, None)
    }

    fn main_system_prompt_text_for_git_tree(
        config: &HarnessConfig,
        capabilities: &CapabilitiesResponse,
        target_git_tree_oid: Option<&str>,
    ) -> String {
        let base = match config
            .system_prompt
            .as_deref()
            .filter(|s| !s.trim().is_empty())
        {
            Some(prompt) => prompt.to_owned(),
            None => default_main_system_prompt(capabilities.supports_vision),
        };
        if !config.load_agents_md {
            return base;
        }
        agents_md::compose_system_prompt_for_git_tree(&base, &config.repo_root, target_git_tree_oid)
    }

    fn session_tools(capabilities: &CapabilitiesResponse) -> Vec<ToolDefinition> {
        build_session_tool_definitions(capabilities)
    }

    fn supports_continue_final_message(&self) -> bool {
        // Helios rejects `continue_final_message` whenever any structured grammar (strict tools or
        // AnswerConstraint) is active, and DeepSeek's prompt encoder rejects it unconditionally.
        !strict_tools_enabled(&self.capabilities) && self.capabilities.tool_parser_kind != "dsml"
    }

    fn prefix_fingerprint(
        config: &HarnessConfig,
        capabilities: &CapabilitiesResponse,
    ) -> String {
        let system_prompt = Self::main_system_prompt_text(config, capabilities);
        Self::prefix_fingerprint_with_prompt(&system_prompt, capabilities)
    }

    fn prefix_fingerprint_with_prompt(
        system_prompt: &str,
        capabilities: &CapabilitiesResponse,
    ) -> String {
        let tools = Self::session_tools(capabilities);
        let mut hasher = Sha256::new();
        hasher.update((system_prompt.len() as u64).to_le_bytes());
        hasher.update(system_prompt.as_bytes());
        hasher.update((tools.len() as u64).to_le_bytes());
        for tool in &tools {
            hasher.update((tool.name.len() as u64).to_le_bytes());
            hasher.update(tool.name.as_bytes());
            hasher.update((tool.description.len() as u64).to_le_bytes());
            hasher.update(tool.description.as_bytes());
            hasher.update((tool.parameters_json.len() as u64).to_le_bytes());
            hasher.update(tool.parameters_json.as_bytes());
            hasher.update([u8::from(tool.strict)]);
        }
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(64);
        for byte in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{byte:02x}");
        }
        hex
    }

    async fn create_fresh_session(
        client: &FlareClient,
        capabilities: &CapabilitiesResponse,
        config: &HarnessConfig,
    ) -> Result<(SessionRecord, u64), HarnessError> {
        let system_msg = text_message(
            Role::System,
            &Self::main_system_prompt_text(config, capabilities),
        );
        let prefix_fingerprint = Self::prefix_fingerprint(config, capabilities);
        let session_id = generate_session_id();
        let created = client
            .create_continuation(CreateContinuationRequest {
                messages: vec![system_msg],
                tools: Self::session_tools(capabilities),
                core_parameters: BTreeMap::new().into_iter().collect(),
                cache_salt: session_id.clone(),
                prefill: true,
                reasoning_effort: config.reasoning_effort.clone(),
            })
            .await?;

        let now = now_unix_ms();
        let git_tree_oid = capture_git_tree_oid(&config.repo_root);
        let record = SessionRecord {
            session_id: session_id.clone(),
            continuation_id: created.continuation_id,
            git_tree_oid,
            model_id: capabilities.model_id.clone(),
            prefix_fingerprint: Some(prefix_fingerprint),
            cache_salt: Some(session_id),
            created_unix_ms: now,
            updated_unix_ms: now,
            title: String::new(),
            checkpoints: Vec::new(),
            transcript_fallback: Vec::new(),
            pending_rewind: None,
        };
        Ok((record, created.consumed_tokens))
    }

    fn is_compacted_transcript(messages: &[StoredMessage]) -> bool {
        messages.first().is_some_and(|m| {
            m.is_compaction_handoff()
                || (m.role == "user" && m.text.starts_with("Compacted session context:\n"))
        })
    }

    fn recover_pending_rewind(
        store: &SessionStore,
        repo_root: &Path,
        record: &mut SessionRecord,
        revision: &mut Option<SessionRevision>,
    ) -> Result<(), HarnessError> {
        let Some(pending) = record.pending_rewind.clone() else {
            return Ok(());
        };
        restore_git_tree_oid(repo_root, &pending.git_tree_oid)?;
        record.pending_rewind = None;
        let (_, rev) = store.commit_staged_rewind(record, Some(pending.previous_log_generation))?;
        *revision = Some(rev);
        Ok(())
    }

    async fn load_or_rebuild_session(
        client: &FlareClient,
        capabilities: &CapabilitiesResponse,
        store: &SessionStore,
        config: &HarnessConfig,
        session_id: &str,
    ) -> Result<(SessionRecord, Option<SessionRevision>, u64), HarnessError> {
        let (mut record, mut revision) = store.load_session_with_revision(session_id)?;
        Self::recover_pending_rewind(store, &config.repo_root, &mut record, &mut revision)?;
        let tokens = Self::attach_record(
            client,
            capabilities,
            store,
            config,
            &mut record,
            &mut revision,
        )
        .await?;
        Ok((record, revision, tokens))
    }

    /// Resolves `record`'s server continuation: keeps the stored continuation when the session's
    /// prefix and model still match and the server holds it, and otherwise rebuilds it from
    /// `transcript_fallback`, persisting the rebuilt continuation. Returns the prompt tokens the
    /// continuation holds.
    async fn attach_record(
        client: &FlareClient,
        capabilities: &CapabilitiesResponse,
        store: &SessionStore,
        config: &HarnessConfig,
        record: &mut SessionRecord,
        revision: &mut Option<SessionRevision>,
    ) -> Result<u64, HarnessError> {
        let expected_fp = Self::prefix_fingerprint(config, capabilities);
        let prefix_matches = record.prefix_fingerprint.as_deref() == Some(expected_fp.as_str())
            && record.model_id == capabilities.model_id;
        if prefix_matches
            && let Ok(info) = client.get_continuation(record.continuation_id.clone()).await
        {
            return Ok(info.consumed_tokens);
        }

        let stale_continuation_id = record.continuation_id.clone();
        let mut messages = vec![text_message(
            Role::System,
            &Self::main_system_prompt_text(config, capabilities),
        )];
        for stored in &record.transcript_fallback {
            messages.push(stored_to_proto_message(stored));
        }
        let rebuilt = client
            .create_continuation(CreateContinuationRequest {
                messages,
                tools: Self::session_tools(capabilities),
                core_parameters: BTreeMap::new().into_iter().collect(),
                cache_salt: record.session_id.clone(),
                prefill: true,
                reasoning_effort: config.reasoning_effort.clone(),
            })
            .await?;
        // Stage and persist the rebuilt metadata before mutating the live record so a failed save
        // leaves the caller able to retry without mistaking the unsaved ID for a persisted session.
        let mut candidate = record.clone();
        candidate.continuation_id = rebuilt.continuation_id.clone();
        candidate.model_id = capabilities.model_id.clone();
        candidate.prefix_fingerprint = Some(expected_fp);
        candidate.cache_salt = Some(candidate.session_id.clone());
        candidate.updated_unix_ms = now_unix_ms();
        let (_, new_revision) = match store.save_session_with_revision(&candidate) {
            Ok(saved) => saved,
            Err(err) => {
                // Retire the newly created server continuation so retries do not leak unused records.
                let _ = client.delete_continuation(rebuilt.continuation_id).await;
                return Err(err.into());
            }
        };
        *record = candidate;
        *revision = Some(new_revision);
        if !stale_continuation_id.is_empty() && stale_continuation_id != record.continuation_id {
            let _ = client.delete_continuation(stale_continuation_id).await;
        }
        Ok(rebuilt.consumed_tokens)
    }

    pub fn session_id(&self) -> &str {
        &self.record.session_id
    }

    pub fn continuation_id(&self) -> &str {
        &self.record.continuation_id
    }

    pub fn capabilities(&self) -> &CapabilitiesResponse {
        &self.capabilities
    }

    pub fn client(&self) -> &FlareClient {
        &self.client
    }

    pub fn repo_root(&self) -> &Path {
        &self.config.repo_root
    }

    pub fn session_record(&self) -> &SessionRecord {
        &self.record
    }

    pub fn last_prompt_tokens(&self) -> u64 {
        self.last_prompt_tokens
    }

    pub fn checkpoints(&self) -> &[TurnCheckpoint] {
        &self.record.checkpoints
    }

    pub fn list_sessions(&self) -> Result<Vec<SessionSummary>, HarnessError> {
        Ok(self.store.list_sessions()?)
    }

    async fn refresh_capabilities(&mut self) {
        if let Ok(latest) = self.client.get_capabilities().await {
            self.capabilities = latest;
        }
    }

    /// Resets the conversation to a fresh continuation while preserving saved past sessions.
    pub async fn clear(&mut self) -> Result<(), HarnessError> {
        self.refresh_capabilities().await;
        let (record, initial_tokens) = Self::create_fresh_session(
            &self.client,
            &self.capabilities,
            &self.config,
        )
        .await?;
        self.record = record;
        self.persisted_revision = None;
        self.last_prompt_tokens = initial_tokens;
        self.touched_files.clear();
        let mut st = self.live_trunk.lock().unwrap();
        st.continuation_pending = false;
        st.anchor = LiveTrunkAnchor {
            continuation_id: self.record.continuation_id.clone(),
            pending_tool_calls: Vec::new(),
        };
        Ok(())
    }

    /// True while the record's continuation id is the one stored for the session and has not been
    /// resolved against the server yet.
    pub fn continuation_pending(&self) -> bool {
        self.live_trunk.lock().unwrap().continuation_pending
    }

    /// Resolves the server continuation of a session that [`AgentSession::connect_deferred`] or
    /// [`AgentSession::resume_local`] took from the local store without contacting the server. The
    /// stored continuation is kept when the session's prefix and model still match and the server
    /// holds it; otherwise it is rebuilt from the fallback transcript. Returns the prompt tokens the
    /// continuation holds.
    pub async fn attach_continuation(&mut self) -> Result<u64, HarnessError> {
        if !self.continuation_pending() {
            return Ok(self.last_prompt_tokens);
        }
        self.refresh_capabilities().await;
        let tokens = Self::attach_record(
            &self.client,
            &self.capabilities,
            &self.store,
            &self.config,
            &mut self.record,
            &mut self.persisted_revision,
        )
        .await?;
        self.last_prompt_tokens = tokens;
        let mut st = self.live_trunk.lock().unwrap();
        st.continuation_pending = false;
        st.anchor = LiveTrunkAnchor {
            continuation_id: self.record.continuation_id.clone(),
            pending_tool_calls: Vec::new(),
        };
        Ok(tokens)
    }

    /// Switches this session to a saved session's stored record, leaving its server continuation
    /// for [`AgentSession::attach_continuation`].
    pub async fn resume_local(&mut self, session_id: &str) -> Result<SessionRecord, HarnessError> {
        let (mut record, mut rev) = self.store.load_session_with_revision(session_id)?;
        Self::recover_pending_rewind(&self.store, &self.config.repo_root, &mut record, &mut rev)?;
        self.record = record.clone();
        self.persisted_revision = rev;
        self.last_prompt_tokens = 0;
        self.touched_files = collect_record_verified_modified_paths(&self.record);
        let mut st = self.live_trunk.lock().unwrap();
        st.continuation_pending = true;
        st.anchor = LiveTrunkAnchor {
            continuation_id: self.record.continuation_id.clone(),
            pending_tool_calls: Vec::new(),
        };
        Ok(record)
    }

    /// Switches this session to an existing saved session ID, rebuilding its continuation if
    /// evicted from server memory.
    ///
    /// Stages the loaded record and attaches/persists it before replacing the active session so a
    /// failed prefill or save leaves the previous session unchanged. Callers that want to display
    /// the stored transcript before contacting the server should use [`AgentSession::resume_local`]
    /// followed by [`AgentSession::attach_continuation`].
    pub async fn resume(&mut self, session_id: &str) -> Result<SessionRecord, HarnessError> {
        let (mut candidate, mut candidate_rev) =
            self.store.load_session_with_revision(session_id)?;
        Self::recover_pending_rewind(
            &self.store,
            &self.config.repo_root,
            &mut candidate,
            &mut candidate_rev,
        )?;
        let latest_caps = self
            .client
            .get_capabilities()
            .await
            .unwrap_or_else(|_| self.capabilities.clone());
        let tokens = Self::attach_record(
            &self.client,
            &latest_caps,
            &self.store,
            &self.config,
            &mut candidate,
            &mut candidate_rev,
        )
        .await?;
        self.capabilities = latest_caps;
        self.record = candidate.clone();
        self.persisted_revision = candidate_rev;
        self.last_prompt_tokens = tokens;
        self.touched_files = collect_record_verified_modified_paths(&self.record);
        let mut st = self.live_trunk.lock().unwrap();
        st.continuation_pending = false;
        st.anchor = LiveTrunkAnchor {
            continuation_id: self.record.continuation_id.clone(),
            pending_tool_calls: Vec::new(),
        };
        Ok(candidate)
    }

    /// Rejects work that would continue a server continuation the session has not resolved yet.
    fn require_continuation(&self) -> Result<(), HarnessError> {
        if self.continuation_pending() {
            return Err(HarnessError::Session {
                code: "CONTINUATION_PENDING".into(),
                message: format!(
                    "session {} is still resolving its server continuation",
                    self.record.session_id
                ),
            });
        }
        Ok(())
    }

    /// Rewinds both the server continuation and repository working tree back to a saved turn
    /// checkpoint (`turn_index = None` rewinds to the most recent checkpoint).
    pub async fn rewind(&mut self, turn_index: Option<usize>) -> Result<TurnCheckpoint, HarnessError> {
        self.require_continuation()?;
        if self.record.checkpoints.is_empty() {
            return Err(HarnessError::NoCheckpoints);
        }
        let target_pos = match turn_index {
            Some(idx) => self
                .record
                .checkpoints
                .iter()
                .position(|cp| cp.turn_index == idx)
                .ok_or(HarnessError::CheckpointNotFound(idx))?,
            None => self.record.checkpoints.len() - 1,
        };
        let checkpoint = self.record.checkpoints[target_pos].clone();
        if checkpoint.transcript_len > self.record.transcript_fallback.len() {
            return Err(HarnessError::Session {
                code: "CHECKPOINT_UNREPLAYABLE".into(),
                message: format!(
                    "checkpoint {} requires {} fallback messages, but the session holds {}",
                    checkpoint.turn_index,
                    checkpoint.transcript_len,
                    self.record.transcript_fallback.len()
                ),
            });
        }
        // Legacy checkpoints carry no prefix fingerprint; against a compacted transcript whose
        // prefix starts with the handoff summary, an in-range numeric offset can no longer be
        // tied to the pre-compaction message layout or git tree.
        if checkpoint.prefix_fingerprint.is_none()
            && Self::is_compacted_transcript(&self.record.transcript_fallback)
        {
            return Err(HarnessError::Session {
                code: "CHECKPOINT_UNREPLAYABLE".into(),
                message: format!(
                    "legacy checkpoint {} has no prefix fingerprint and cannot be replayed against a compacted transcript",
                    checkpoint.turn_index
                ),
            });
        }

        let target_prompt = Self::main_system_prompt_text_for_git_tree(
            &self.config,
            &self.capabilities,
            checkpoint.git_tree_oid.as_deref(),
        );
        let expected_fp = Self::prefix_fingerprint_with_prompt(&target_prompt, &self.capabilities);
        let prefix_matches =
            checkpoint.prefix_fingerprint.as_deref() == Some(expected_fp.as_str())
                && self.record.model_id == self.capabilities.model_id;
        let mut newly_created_cont: Option<String> = None;
        let (restored_cont, restored_tokens, next_caps, next_model_id, next_fp, next_cache_salt) =
            if prefix_matches
                && let Ok(info) = self
                    .client
                    .get_continuation(checkpoint.continuation_id.clone())
                    .await
            {
                (
                    checkpoint.continuation_id.clone(),
                    info.consumed_tokens,
                    self.capabilities.clone(),
                    self.record.model_id.clone(),
                    Some(expected_fp),
                    checkpoint
                        .cache_salt
                        .clone()
                        .or_else(|| self.record.cache_salt.clone()),
                )
            } else {
                let latest_caps = self
                    .client
                    .get_capabilities()
                    .await
                    .unwrap_or_else(|_| self.capabilities.clone());
                let rebuilt_prompt = if latest_caps.supports_vision
                    == self.capabilities.supports_vision
                {
                    target_prompt
                } else {
                    Self::main_system_prompt_text_for_git_tree(
                        &self.config,
                        &latest_caps,
                        checkpoint.git_tree_oid.as_deref(),
                    )
                };
                let rebuilt_fp =
                    Self::prefix_fingerprint_with_prompt(&rebuilt_prompt, &latest_caps);
                let mut messages = vec![text_message(Role::System, &rebuilt_prompt)];
                for stored in &self.record.transcript_fallback[..checkpoint.transcript_len] {
                    messages.push(stored_to_proto_message(stored));
                }
                let rebuilt = self
                    .client
                    .create_continuation(CreateContinuationRequest {
                        messages,
                        tools: Self::session_tools(&latest_caps),
                        core_parameters: BTreeMap::new().into_iter().collect(),
                        cache_salt: self.record.session_id.clone(),
                        prefill: true,
                        reasoning_effort: self.config.reasoning_effort.clone(),
                    })
                    .await?;
                newly_created_cont = Some(rebuilt.continuation_id.clone());
                (
                    rebuilt.continuation_id,
                    rebuilt.consumed_tokens,
                    latest_caps.clone(),
                    latest_caps.model_id,
                    Some(rebuilt_fp),
                    Some(self.record.session_id.clone()),
                )
            };

        let mut candidate = self.record.clone();
        candidate.transcript_fallback.truncate(checkpoint.transcript_len);
        candidate.checkpoints.truncate(target_pos);
        candidate.continuation_id = restored_cont;
        candidate.model_id = next_model_id;
        candidate.prefix_fingerprint = next_fp;
        candidate.cache_salt = next_cache_salt;
        candidate.git_tree_oid = checkpoint.git_tree_oid.clone();
        candidate.pending_rewind = None;
        candidate.updated_unix_ms = now_unix_ms();

        let new_revision = if let Some(oid) = checkpoint.git_tree_oid.as_deref() {
            let (_, _staged_rev, prev_gen) =
                match self.store.save_session_staged_rewind(&candidate, oid) {
                    Ok(saved) => saved,
                    Err(err) => {
                        if let Some(cont_id) = newly_created_cont {
                            let _ = self.client.delete_continuation(cont_id).await;
                        }
                        return Err(err.into());
                    }
                };
            if let Err(err) = restore_git_tree_oid(&self.config.repo_root, oid) {
                match self.store.save_session_with_revision(&self.record) {
                    Ok((_, restored_rev)) => self.persisted_revision = Some(restored_rev),
                    Err(_) => self.persisted_revision = None,
                }
                if let Some(cont_id) = newly_created_cont {
                    let _ = self.client.delete_continuation(cont_id).await;
                }
                return Err(err.into());
            }
            match self.store.commit_staged_rewind(&candidate, prev_gen) {
                Ok((_, rev)) => rev,
                Err(err) => {
                    if let Some(cont_id) = newly_created_cont {
                        let _ = self.client.delete_continuation(cont_id).await;
                    }
                    return Err(err.into());
                }
            }
        } else {
            match self.store.save_session_with_revision(&candidate) {
                Ok((_, rev)) => rev,
                Err(err) => {
                    if let Some(cont_id) = newly_created_cont {
                        let _ = self.client.delete_continuation(cont_id).await;
                    }
                    return Err(err.into());
                }
            }
        };

        self.capabilities = next_caps;
        self.record = candidate;
        self.persisted_revision = Some(new_revision);
        self.last_prompt_tokens = restored_tokens;
        self.touched_files = collect_record_verified_modified_paths(&self.record);
        self.set_live_trunk_anchor(self.record.continuation_id.clone(), Vec::new());
        Ok(checkpoint)
    }

    /// Creates a new saved session sharing the current continuation ID without copying KV cache.
    pub fn fork(&self, name: Option<String>) -> Result<SessionRecord, HarnessError> {
        self.require_continuation()?;
        let now = now_unix_ms();
        let title = name
            .map(|n| n.trim().to_owned())
            .filter(|n| !n.is_empty())
            .unwrap_or_else(|| {
                if self.record.title.is_empty() {
                    format!("fork of {}", self.record.session_id)
                } else {
                    format!("{} (fork)", self.record.title)
                }
            });
        let forked = SessionRecord {
            session_id: generate_session_id(),
            continuation_id: self.record.continuation_id.clone(),
            git_tree_oid: capture_git_tree_oid(&self.config.repo_root)
                .or_else(|| self.record.git_tree_oid.clone()),
            model_id: self.record.model_id.clone(),
            prefix_fingerprint: self.record.prefix_fingerprint.clone(),
            cache_salt: self.record.known_cache_salt().map(str::to_owned),
            created_unix_ms: now,
            updated_unix_ms: now,
            title,
            checkpoints: self.record.checkpoints.clone(),
            transcript_fallback: self.record.transcript_fallback.clone(),
            pending_rewind: None,
        };
        self.store.save_session(&forked)?;
        Ok(forked)
    }

    /// Executes an interactive `/probe <question>` via an isolated read-only `scout` worker
    /// without mutating the main trunk continuation or repository.
    pub async fn run_probe(
        &mut self,
        question: &str,
        cancel_rx: watch::Receiver<bool>,
        approval: &dyn ApprovalHandler,
    ) -> Result<ScoutResult, HarnessError> {
        self.run_probe_with_events(question, cancel_rx, |_| {}, approval)
            .await
    }

    async fn rebuild_trunk_continuation(&mut self) -> Result<String, HarnessError> {
        self.refresh_capabilities().await;
        let mut messages = vec![text_message(
            Role::System,
            &Self::main_system_prompt_text(&self.config, &self.capabilities),
        )];
        for stored in &self.record.transcript_fallback {
            messages.push(stored_to_proto_message(stored));
        }
        let rebuilt = self
            .client
            .create_continuation(CreateContinuationRequest {
                messages,
                tools: Self::session_tools(&self.capabilities),
                core_parameters: BTreeMap::new().into_iter().collect(),
                cache_salt: self.record.session_id.clone(),
                prefill: true,
                reasoning_effort: self.config.reasoning_effort.clone(),
            })
            .await?;
        self.record.continuation_id = rebuilt.continuation_id.clone();
        self.record.model_id = self.capabilities.model_id.clone();
        self.record.prefix_fingerprint = Some(Self::prefix_fingerprint(
            &self.config,
            &self.capabilities,
        ));
        self.record.cache_salt = Some(self.record.session_id.clone());
        self.record.updated_unix_ms = now_unix_ms();
        self.last_prompt_tokens = rebuilt.consumed_tokens;
        if !self.record.transcript_fallback.is_empty() {
            let (_, rev) = self.store.save_session_with_revision(&self.record)?;
            self.persisted_revision = Some(rev);
        }
        self.set_live_trunk_anchor(self.record.continuation_id.clone(), Vec::new());
        Ok(rebuilt.continuation_id)
    }

    /// Executes `/probe <question>` while streaming live worker tool events to `on_event`.
    pub async fn run_probe_with_events<F>(
        &mut self,
        question: &str,
        cancel_rx: watch::Receiver<bool>,
        on_event: F,
        approval: &dyn ApprovalHandler,
    ) -> Result<ScoutResult, HarnessError>
    where
        F: FnMut(AgentEvent),
    {
        self.run_probe_steerable(question, cancel_rx, None, on_event, approval)
            .await
    }

    /// Executes `/probe <question>` with optional mid-transaction steering.
    pub async fn run_probe_steerable<F>(
        &mut self,
        question: &str,
        cancel_rx: watch::Receiver<bool>,
        steer: Option<SteerChannel>,
        mut on_event: F,
        approval: &dyn ApprovalHandler,
    ) -> Result<ScoutResult, HarnessError>
    where
        F: FnMut(AgentEvent),
    {
        self.require_continuation()?;
        let q = question.trim().to_owned();
        if q.is_empty() {
            return Ok(ScoutResult {
                question: q,
                success: false,
                summary: "probe question must not be empty".into(),
                pins: Vec::new(),
                dropped_pins: 0,
                image_pins: Vec::new(),
                dropped_image_pins: 0,
                deleted_continuations: 0,
                formatted: "Summary: probe question must not be empty".into(),
            });
        }
        let denied = Arc::new(AtomicBool::new(false));
        let mut parent_id = self.record.continuation_id.clone();
        if let Err(ClientError::Grpc(status)) =
            self.client.get_continuation(parent_id.clone()).await
            && status.code() == tonic::Code::NotFound
        {
            let old_id = parent_id;
            parent_id = self.rebuild_trunk_continuation().await?;
            on_event(AgentEvent::Warning {
                message: format!(
                    "Server continuation {old_id} was missing; rebuilt {parent_id} from saved transcript."
                ),
            });
        }
        let mut results = self
            .execute_readonly_batch(
                ForkKind::Scout,
                &parent_id,
                &[],
                vec![("probe".to_owned(), q.clone())],
                &cancel_rx,
                steer.as_ref(),
                0,
                &mut on_event,
                approval,
                denied,
            )
            .await?;
        let (_, res, _) = results.remove(0);
        Ok(res)
    }

    /// Executes one full user turn (including parallel `scout`, `audit`, and `modify` tool loops)
    /// and updates the saved session record and turn-boundary checkpoint.
    pub async fn run_turn<F>(
        &mut self,
        user_prompt: &str,
        answer_format: AnswerFormat,
        cancel_rx: watch::Receiver<bool>,
        on_event: F,
        approval: &dyn ApprovalHandler,
    ) -> Result<TurnResult, HarnessError>
    where
        F: FnMut(AgentEvent),
    {
        self.run_turn_steerable(
            user_prompt,
            answer_format,
            cancel_rx,
            None,
            on_event,
            approval,
        )
        .await
    }

    /// Executes one user turn with optional mid-turn steering across the trunk and active workers.
    pub async fn run_turn_steerable<F>(
        &mut self,
        user_prompt: &str,
        answer_format: AnswerFormat,
        cancel_rx: watch::Receiver<bool>,
        steer: Option<SteerChannel>,
        mut on_event: F,
        approval: &dyn ApprovalHandler,
    ) -> Result<TurnResult, HarnessError>
    where
        F: FnMut(AgentEvent),
    {
        self.require_continuation()?;
        let mut pre_turn_continuation = self.record.continuation_id.clone();
        let pre_turn_tree = capture_git_tree_oid(&self.config.repo_root);
        let pre_turn_transcript_len = self.record.transcript_fallback.len();
        let pre_turn_checkpoint_len = self.record.checkpoints.len();

        let checkpoint_summary: String = user_prompt.trim().chars().take(80).collect();
        if self.record.title.is_empty() && !checkpoint_summary.is_empty() {
            self.record.title = checkpoint_summary.clone();
        }
        self.record.checkpoints.push(TurnCheckpoint {
            turn_index: self.record.checkpoints.len() + 1,
            continuation_id: pre_turn_continuation.clone(),
            git_tree_oid: pre_turn_tree.clone(),
            summary: checkpoint_summary,
            created_unix_ms: now_unix_ms(),
            transcript_len: pre_turn_transcript_len,
            prefix_fingerprint: self.record.prefix_fingerprint.clone(),
            cache_salt: self.record.known_cache_salt().map(str::to_owned),
            uncommitted_modified_files: Vec::new(),
        });

        let defer_lark_answer =
            strict_tools_enabled(&self.capabilities) && matches!(answer_format, AnswerFormat::Lark(_));
        let effective_user_prompt = if defer_lark_answer {
            user_prompt.to_owned()
        } else {
            match answer_format.prompt_instruction() {
                Some(instr) => format!("{user_prompt}\n\n{instr}"),
                None => user_prompt.to_owned(),
            }
        };
        let mut delta_messages = vec![text_message(Role::User, &effective_user_prompt)];
        let mut pending_transcript = vec![StoredMessage {
            role: "user".into(),
            text: effective_user_prompt,
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
            is_error: false,
            image_urls: Vec::new(),
            metadata: None,
        }];

        let denied_flag = Arc::new(AtomicBool::new(false));
        let mut all_tool_cards: Vec<ToolCard> = Vec::new();
        let mut turn_merged_edits: BTreeMap<String, String> = BTreeMap::new();
        let mut final_text = String::new();
        let mut final_reasoning = String::new();
        let mut final_finish_reason = String::new();
        let mut last_prompt_tokens: u64 = self.last_prompt_tokens;
        let mut last_reused_tokens: u64 = 0;
        let mut total_output_tokens: u64 = 0;
        let mut tool_rounds: usize = 0;
        let mut cancelled = false;
        let mut loop_breaks_used: usize = 0;
        let mut loop_break_base_len: Option<usize> = None;
        let mut kept_break_reasoning: Option<String> = None;
        let mut last_call_signature: Option<Vec<(String, String)>> = None;
        let mut consecutive_identical_calls: usize = 0;
        let mut rebuilt_after_not_found = false;
        let mut continue_final_message = String::new();
        let mut current_continuation_id = pre_turn_continuation.clone();
        let mut ephemeral_trunk_cont: Option<String> = None;
        let mut trunk_steer_cursor: u64 = 0;
        let supports_continue =
            self.supports_continue_final_message() && matches!(answer_format, AnswerFormat::None);
        let strict_tools_active = strict_tools_enabled(&self.capabilities);

        self.set_live_trunk_anchor(pre_turn_continuation.clone(), Vec::new());

        let loop_res: Result<(), HarnessError> = 'turn_loop: loop {
            if *cancel_rx.borrow() {
                cancelled = true;
                break Ok(());
            }
            if let Some(ref sc) = steer {
                for ts in sc.take_for_trunk(&mut trunk_steer_cursor) {
                    let msg_text = if ts.delivered_to_workers {
                        format_trunk_worker_steer_notice(&ts.text)
                    } else {
                        on_event(AgentEvent::Steered {
                            message: ts.text.clone(),
                        });
                        ts.text
                    };
                    delta_messages.push(text_message(Role::User, &msg_text));
                    pending_transcript.push(StoredMessage {
                        role: "user".into(),
                        text: msg_text,
                        reasoning: None,
                        tool_calls: Vec::new(),
                        tool_call_id: None,
                        tool_name: None,
                        is_error: false,
                        image_urls: Vec::new(),
                        metadata: None,
                    });
                }
            }
            let require_exact_prefix =
                tool_rounds > 0 && continue_final_message.is_empty() && loop_breaks_used == 0;
            let turn_answer_constraint = if defer_lark_answer {
                None
            } else {
                answer_format.to_proto()
            };
            let step = match self
                .stream_single_turn(
                    &current_continuation_id,
                    delta_messages.clone(),
                    strict_tools_active.then(|| allowed_tool_choice(MAIN_ALLOWED_TOOLS, false)),
                    true,
                    turn_answer_constraint,
                    None,
                    continue_final_message.clone(),
                    require_exact_prefix,
                    SingleTurnOverrides::default(),
                    &cancel_rx,
                    steer.as_ref().map(|s| (s, trunk_steer_cursor)),
                    &mut on_event,
                    true,
                )
                .await
            {
                Ok(step) => step,
                Err(HarnessError::Session { ref code, .. })
                    if code == "not_found"
                        && tool_rounds == 0
                        && current_continuation_id == pre_turn_continuation
                        && !rebuilt_after_not_found =>
                {
                    rebuilt_after_not_found = true;
                    let old_id = pre_turn_continuation.clone();
                    match self.rebuild_trunk_continuation().await {
                        Ok(rebuilt_id) => {
                            pre_turn_continuation = rebuilt_id.clone();
                            current_continuation_id = rebuilt_id.clone();
                            if let Some(cp) = self.record.checkpoints.last_mut() {
                                cp.continuation_id = rebuilt_id.clone();
                                cp.prefix_fingerprint = self.record.prefix_fingerprint.clone();
                                cp.cache_salt = self.record.cache_salt.clone();
                            }
                            on_event(AgentEvent::Warning {
                                message: format!(
                                    "Server continuation {old_id} was missing; rebuilt {rebuilt_id} from saved transcript."
                                ),
                            });
                            continue;
                        }
                        Err(err) => break Err(err),
                    }
                }
                Err(err) => break Err(err),
            };
            continue_final_message.clear();

            match step {
                SingleTurnOutcome::Cancelled => {
                    cancelled = true;
                    break Ok(());
                }
                SingleTurnOutcome::Steered => {
                    if let Some(base_len) = loop_break_base_len.take() {
                        delta_messages.truncate(base_len);
                        kept_break_reasoning = None;
                    }
                    if let Some(ref sc) = steer {
                        for ts in sc.take_for_trunk(&mut trunk_steer_cursor) {
                            let msg_text = if ts.delivered_to_workers {
                                format_trunk_worker_steer_notice(&ts.text)
                            } else {
                                on_event(AgentEvent::Steered {
                                    message: ts.text.clone(),
                                });
                                ts.text
                            };
                            delta_messages.push(text_message(Role::User, &msg_text));
                            pending_transcript.push(StoredMessage {
                                role: "user".into(),
                                text: msg_text,
                                reasoning: None,
                                tool_calls: Vec::new(),
                                tool_call_id: None,
                                tool_name: None,
                                is_error: false,
                                image_urls: Vec::new(),
                                metadata: None,
                            });
                        }
                    }
                    continue;
                }
                SingleTurnOutcome::LoopDetected {
                    detection,
                    clean_reasoning,
                } => {
                    if loop_breaks_used < MAX_LOOP_BREAKS_PER_TURN {
                        loop_breaks_used += 1;
                        if let Some(base_len) = loop_break_base_len {
                            delta_messages.truncate(base_len);
                        } else {
                            loop_break_base_len = Some(delta_messages.len());
                        }
                        let kept = clean_reasoning.chars().count();
                        let use_continue =
                            supports_continue && kept >= MIN_KEPT_REASONING_CHARS;
                        on_event(AgentEvent::LoopBroken {
                            reason: detection.reason.clone(),
                            kept_reasoning_chars: if use_continue { kept } else { 0 },
                        });
                        if use_continue {
                            kept_break_reasoning = Some(clean_reasoning.clone());
                            delta_messages.push(ConversationMessage {
                                role: Role::Assistant as i32,
                                parts: vec![MessagePart {
                                    part: Some(message_part::Part::Reasoning(clean_reasoning)),
                                }],
                                phase: String::new(),
                            });
                            continue_final_message = "content".to_owned();
                        } else {
                            kept_break_reasoning = None;
                            delta_messages.push(text_message(
                                Role::User,
                                "You entered a repetition loop. Stop repeating and give a concise direct action or final answer.",
                            ));
                        }
                        continue;
                    }
                    on_event(AgentEvent::Warning {
                        message: format!(
                            "loop detected after {} breaks ({}); ending turn",
                            MAX_LOOP_BREAKS_PER_TURN, detection.reason
                        ),
                    });
                    cancelled = true;
                    break Ok(());
                }
                SingleTurnOutcome::Completed(done) => {
                    loop_break_base_len = None;
                    let merged_reasoning =
                        match (kept_break_reasoning.take(), done.reasoning.is_empty()) {
                            (Some(kept), true) => kept,
                            (Some(kept), false) => format!("{kept}\n{}", done.reasoning),
                            (None, _) => done.reasoning,
                        };
                    // Any forks branching off the previous intermediate trunk continuation have
                    // already joined; delete that superseded intermediate continuation immediately
                    // so multi-round turns keep O(1) live trunk records in ContinuationStore.
                    if let Some(prev_ephemeral) = ephemeral_trunk_cont.take()
                        && prev_ephemeral != pre_turn_continuation
                        && prev_ephemeral != done.continuation_id
                    {
                        self.retire_ephemeral_continuation(prev_ephemeral).await;
                    }
                    if !done.continuation_id.is_empty()
                        && done.continuation_id != pre_turn_continuation
                    {
                        ephemeral_trunk_cont = Some(done.continuation_id.clone());
                    }
                    current_continuation_id = done.continuation_id.clone();
                    self.set_live_trunk_anchor(
                        current_continuation_id.clone(),
                        done.tool_calls.clone(),
                    );
                    last_prompt_tokens = done.prompt_tokens;
                    last_reused_tokens = done.reused_tokens;
                    total_output_tokens += done.output_tokens;
                    final_finish_reason = done.finish_reason.clone();

                    if done.tool_calls.is_empty() {
                        final_text = done.text.clone();
                        final_reasoning = merged_reasoning.clone();
                        pending_transcript.push(StoredMessage {
                            role: "assistant".into(),
                            text: done.text.clone(),
                            reasoning: (!merged_reasoning.is_empty()).then_some(merged_reasoning),
                            tool_calls: Vec::new(),
                            tool_call_id: None,
                            tool_name: None,
                            is_error: false,
                            image_urls: Vec::new(),
                            metadata: None,
                        });
                        if defer_lark_answer && !*cancel_rx.borrow() {
                            let lark_prompt =
                                answer_format.prompt_instruction().unwrap_or_default();
                            let lark_step = match self
                                .stream_single_turn(
                                    &current_continuation_id,
                                    vec![text_message(Role::User, &lark_prompt)],
                                    Some(allowed_tool_choice(&[], false)),
                                    false,
                                    answer_format.to_proto(),
                                    None,
                                    String::new(),
                                    false,
                                    SingleTurnOverrides::default(),
                                    &cancel_rx,
                                    steer.as_ref().map(|s| (s, trunk_steer_cursor)),
                                    &mut on_event,
                                    true,
                                )
                                .await
                            {
                                Ok(step) => step,
                                Err(err) => break 'turn_loop Err(err),
                            };
                            match lark_step {
                                SingleTurnOutcome::Completed(lark_done) => {
                            if let Some(prev_ephemeral) = ephemeral_trunk_cont.take()
                                && prev_ephemeral != pre_turn_continuation
                                && prev_ephemeral != lark_done.continuation_id
                            {
                                self.retire_ephemeral_continuation(prev_ephemeral).await;
                            }
                            if !lark_done.continuation_id.is_empty()
                                && lark_done.continuation_id != pre_turn_continuation
                            {
                                ephemeral_trunk_cont =
                                    Some(lark_done.continuation_id.clone());
                            }
                            current_continuation_id = lark_done.continuation_id;
                            self.set_live_trunk_anchor(current_continuation_id.clone(), Vec::new());
                                    last_prompt_tokens = lark_done.prompt_tokens;
                                    last_reused_tokens = lark_done.reused_tokens;
                                    total_output_tokens += lark_done.output_tokens;
                                    final_finish_reason = lark_done.finish_reason;
                                    final_text = lark_done.text.clone();
                                    final_reasoning = lark_done.reasoning.clone();
                                    pending_transcript.push(StoredMessage {
                                        role: "user".into(),
                                        text: lark_prompt,
                                        reasoning: None,
                                        tool_calls: Vec::new(),
                                        tool_call_id: None,
                                        tool_name: None,
                                        is_error: false,
                                        image_urls: Vec::new(),
                                        metadata: None,
                                    });
                                    pending_transcript.push(StoredMessage {
                                        role: "assistant".into(),
                                        text: lark_done.text,
                                        reasoning: (!lark_done.reasoning.is_empty())
                                            .then_some(lark_done.reasoning),
                                        tool_calls: Vec::new(),
                                        tool_call_id: None,
                                        tool_name: None,
                                        is_error: false,
                                        image_urls: Vec::new(),
                                        metadata: None,
                                    });
                                }
                                SingleTurnOutcome::Steered => {
                                    delta_messages = Vec::new();
                                    continue 'turn_loop;
                                }
                                SingleTurnOutcome::Cancelled
                                | SingleTurnOutcome::LoopDetected { .. } => {
                                    cancelled = true;
                                }
                            }
                        }
                        if !cancelled
                            && steer
                                .as_ref()
                                .is_some_and(|sc| sc.has_unread(trunk_steer_cursor))
                        {
                            delta_messages = Vec::new();
                            continue 'turn_loop;
                        }
                        break Ok(());
                    }

                    tool_rounds += 1;
                    pending_transcript.push(StoredMessage {
                        role: "assistant".into(),
                        text: done.text,
                        reasoning: (!merged_reasoning.is_empty()).then_some(merged_reasoning),
                        tool_calls: done
                            .tool_calls
                            .iter()
                            .map(|tc| StoredToolCall {
                                id: tc.id.clone(),
                                name: tc.name.clone(),
                                arguments_json: tc.arguments_json.clone(),
                            })
                            .collect(),
                        tool_call_id: None,
                        tool_name: None,
                        is_error: false,
                        image_urls: Vec::new(),
                        metadata: None,
                    });

                    // Detect cross-round identical tool-call loops without imposing arbitrary
                    // round caps on distinct productive work.
                    let call_sig: Vec<(String, String)> = done
                        .tool_calls
                        .iter()
                        .map(|tc| (tc.name.clone(), tc.arguments_json.clone()))
                        .collect();
                    if last_call_signature.as_ref() == Some(&call_sig) {
                        consecutive_identical_calls += 1;
                    } else {
                        last_call_signature = Some(call_sig);
                        consecutive_identical_calls = 0;
                    }
                    if consecutive_identical_calls >= 3 {
                        on_event(AgentEvent::Warning {
                            message: "repeated identical tool calls detected across 4 consecutive trunk rounds; ending turn".into(),
                        });
                        cancelled = true;
                        break 'turn_loop Ok(());
                    }
                    if consecutive_identical_calls == 2 {
                        let mut nudge = String::from(
                            "Repeated identical tool call detected across 3 consecutive rounds. Do NOT repeat the same tool call; take a different action or emit your final answer now.",
                        );
                        if let Some(instr) = answer_format.prompt_instruction() {
                            nudge.push('\n');
                            nudge.push_str(&instr);
                        }
                        delta_messages = Vec::with_capacity(done.tool_calls.len());
                        for tc in &done.tool_calls {
                            let card = error_tool_card(tc, "Repeated tool call", nudge.clone());
                            on_event(AgentEvent::ToolResult { card: card.clone() });
                            all_tool_cards.push(card.clone());
                            delta_messages.push(ConversationMessage {
                                role: Role::Tool as i32,
                                parts: vec![MessagePart {
                                    part: Some(message_part::Part::ToolResult(ToolResultPart {
                                        id: card.call_id.clone(),
                                        name: card.name.clone(),
                                        content: card.content.clone(),
                                        is_error: true,
                                        image_urls: Vec::new(),
                                    })),
                                }],
                                phase: String::new(),
                            });
                            pending_transcript.push(StoredMessage {
                                role: "tool".into(),
                                text: card.content,
                                reasoning: None,
                                tool_calls: Vec::new(),
                                tool_call_id: Some(card.call_id),
                                tool_name: Some(card.name),
                                is_error: true,
                                image_urls: Vec::new(),
                                metadata: None,
                            });
                        }
                        continue;
                    }

                    // Partition main orchestrator calls: scout -> audit -> modify -> unknown.
                    let mut scout_calls: Vec<(ToolCallPart, String)> = Vec::new();
                    let mut audit_calls: Vec<(ToolCallPart, String)> = Vec::new();
                    let mut modify_calls: Vec<(ToolCallPart, String)> = Vec::new();
                    let mut results_by_call_id: BTreeMap<
                        String,
                        (ToolCard, Vec<String>, Option<StoredMessageMetadata>),
                    > = BTreeMap::new();

                    for tc in &done.tool_calls {
                        match tc.name.as_str() {
                            "scout" => match parse_scout_args(&tc.arguments_json) {
                                Ok(question) => scout_calls.push((tc.clone(), question)),
                                Err(err) => {
                                    results_by_call_id.insert(
                                        tc.id.clone(),
                                        (
                                            error_tool_card(tc, "Scout (invalid args)", err),
                                            Vec::new(),
                                            None,
                                        ),
                                    );
                                }
                            },
                            "audit" => match parse_audit_args(&tc.arguments_json) {
                                Ok(question) => audit_calls.push((tc.clone(), question)),
                                Err(err) => {
                                    results_by_call_id.insert(
                                        tc.id.clone(),
                                        (
                                            error_tool_card(tc, "Audit (invalid args)", err),
                                            Vec::new(),
                                            None,
                                        ),
                                    );
                                }
                            },
                            "modify" => match parse_modify_args(&tc.arguments_json) {
                                Ok(task) => modify_calls.push((tc.clone(), task)),
                                Err(err) => {
                                    results_by_call_id.insert(
                                        tc.id.clone(),
                                        (
                                            error_tool_card(tc, "Modify (invalid args)", err),
                                            Vec::new(),
                                            None,
                                        ),
                                    );
                                }
                            },
                            other => {
                                results_by_call_id.insert(
                                    tc.id.clone(),
                                    (
                                        error_tool_card(
                                            tc,
                                            format!("Disallowed tool {other}"),
                                            format!(
                                                "Tool `{other}` is not callable on the main thread; dispatch a `scout`, `audit`, or `modify` transaction first."
                                            ),
                                        ),
                                        Vec::new(),
                                        None,
                                    ),
                                );
                            }
                        }
                    }

                    // 1. Concurrent read-only `scout` batch forked directly off `current_continuation_id`.
                    let round_terminate_baseline = steer
                        .as_ref()
                        .map_or(0, SteerChannel::worker_terminate_seq);
                    if !scout_calls.is_empty() && !*cancel_rx.borrow() {
                        let started = Instant::now();
                        let batch_inputs: Vec<(String, String)> = scout_calls
                            .iter()
                            .map(|(tc, q)| (tc.id.clone(), q.clone()))
                            .collect();
                        let batch_results = match self
                            .execute_readonly_batch(
                                ForkKind::Scout,
                                &current_continuation_id,
                                &done.tool_calls,
                                batch_inputs,
                                &cancel_rx,
                                steer.as_ref(),
                                trunk_steer_cursor,
                                &mut on_event,
                                approval,
                                denied_flag.clone(),
                            )
                            .await
                        {
                            Ok(res) => res,
                            Err(err) => break Err(err),
                        };
                        let elapsed = started.elapsed().as_millis() as u64;
                        for ((tc, _), (_, res, executed_commands)) in
                            scout_calls.into_iter().zip(batch_results)
                        {
                            let pin_counts = if res.image_pins.is_empty() {
                                format!("{} pins", res.pins.len())
                            } else {
                                format!(
                                    "{} pins, {} image(s)",
                                    res.pins.len(),
                                    res.image_pins.len()
                                )
                            };
                            let summary =
                                format!("{} ({pin_counts})", clamp_summary(&res.summary, 64));
                            let inspected_files =
                                collect_hydrated_pin_paths(&res.pins, &res.image_pins, &[]);
                            let image_urls: Vec<String> = res
                                .image_pins
                                .into_iter()
                                .map(|img| img.data_url)
                                .collect();
                            let meta = StoredMessageMetadata {
                                modified_files: Vec::new(),
                                inspected_files,
                                executed_commands,
                                compaction_handoff: None,
                            };
                            let metadata = (!meta.is_empty()).then_some(meta);
                            results_by_call_id.insert(
                                tc.id.clone(),
                                (
                                    ToolCard {
                                        call_id: tc.id,
                                        name: tc.name,
                                        arguments_json: tc.arguments_json,
                                        summary,
                                        content: res.formatted,
                                        is_error: !res.success,
                                        diff: None,
                                        spill_log_path: None,
                                        elapsed_ms: elapsed,
                                    },
                                    image_urls,
                                    metadata,
                                ),
                            );
                        }
                    }

                    // 1b. Concurrent read-only `audit` batch forked directly off `current_continuation_id`.
                    if !audit_calls.is_empty() && !*cancel_rx.borrow() {
                        let steered_before_audit = steer.as_ref().is_some_and(|sc| {
                            sc.has_unread(trunk_steer_cursor)
                                || sc.terminated_since(round_terminate_baseline)
                        });
                        if steered_before_audit {
                            for (tc, _) in audit_calls {
                                results_by_call_id.insert(
                                    tc.id.clone(),
                                    (
                                        error_tool_card(
                                            &tc,
                                            "Skipped (user steered)",
                                            "Skipped because the user sent mid-turn steering; re-evaluate after reading the user's message.".into(),
                                        ),
                                        Vec::new(),
                                        None,
                                    ),
                                );
                            }
                        } else {
                            let started = Instant::now();
                            let batch_inputs: Vec<(String, String)> = audit_calls
                                .iter()
                                .map(|(tc, q)| (tc.id.clone(), q.clone()))
                                .collect();
                            let batch_results = match self
                                .execute_readonly_batch(
                                    ForkKind::Audit,
                                    &current_continuation_id,
                                    &done.tool_calls,
                                    batch_inputs,
                                    &cancel_rx,
                                    steer.as_ref(),
                                    trunk_steer_cursor,
                                    &mut on_event,
                                    approval,
                                    denied_flag.clone(),
                                )
                                .await
                            {
                                Ok(res) => res,
                                Err(err) => break Err(err),
                            };
                            let elapsed = started.elapsed().as_millis() as u64;
                            for ((tc, _), (_, res, executed_commands)) in
                                audit_calls.into_iter().zip(batch_results)
                            {
                                let pin_counts = if res.image_pins.is_empty() {
                                    format!("{} pins", res.pins.len())
                                } else {
                                    format!(
                                        "{} pins, {} image(s)",
                                        res.pins.len(),
                                        res.image_pins.len()
                                    )
                                };
                                let summary =
                                    format!("{} ({pin_counts})", clamp_summary(&res.summary, 64));
                                let inspected_files =
                                    collect_hydrated_pin_paths(&res.pins, &res.image_pins, &[]);
                                let image_urls: Vec<String> = res
                                    .image_pins
                                    .into_iter()
                                    .map(|img| img.data_url)
                                    .collect();
                                let meta = StoredMessageMetadata {
                                    modified_files: Vec::new(),
                                    inspected_files,
                                    executed_commands,
                                    compaction_handoff: None,
                                };
                                let metadata = (!meta.is_empty()).then_some(meta);
                                results_by_call_id.insert(
                                    tc.id.clone(),
                                    (
                                        ToolCard {
                                            call_id: tc.id,
                                            name: tc.name,
                                            arguments_json: tc.arguments_json,
                                            summary,
                                            content: res.formatted,
                                            is_error: !res.success,
                                            diff: None,
                                            spill_log_path: None,
                                            elapsed_ms: elapsed,
                                        },
                                        image_urls,
                                        metadata,
                                    ),
                                );
                            }
                        }
                    }

                    // If a steer or worker termination arrived during an earlier batch in a mixed
                    // round, skip unstarted subsequent phases so the trunk re-evaluates first.
                    let steered_before_modify = steer.as_ref().is_some_and(|sc| {
                        sc.has_unread(trunk_steer_cursor)
                            || sc.terminated_since(round_terminate_baseline)
                    });

                    // 2. Concurrent `modify` batch forked directly off `current_continuation_id`.
                    if !modify_calls.is_empty() && !*cancel_rx.borrow() {
                        if steered_before_modify {
                            for (tc, _) in modify_calls {
                                results_by_call_id.insert(
                                    tc.id.clone(),
                                    (
                                        error_tool_card(
                                            &tc,
                                            "Skipped (user steered)",
                                            "Skipped because the user sent mid-turn steering; re-evaluate after reading the user's message.".into(),
                                        ),
                                        Vec::new(),
                                        None,
                                    ),
                                );
                            }
                        } else {
                            let cards = match self
                                .execute_modify_batch(
                                    &current_continuation_id,
                                    &done.tool_calls,
                                    modify_calls,
                                    &cancel_rx,
                                    steer.as_ref(),
                                    trunk_steer_cursor,
                                    &mut on_event,
                                    approval,
                                    denied_flag.clone(),
                                )
                                .await
                            {
                                Ok(cards) => cards,
                                Err(err) => break Err(err),
                            };
                            for (card, image_urls, metadata) in cards {
                                if let Some(meta) = &metadata {
                                    for edit in &meta.modified_files {
                                        if let Some(path) = canonical_structured_path(&edit.path) {
                                            turn_merged_edits.insert(path, edit.op.clone());
                                        }
                                    }
                                }
                                results_by_call_id
                                    .insert(card.call_id.clone(), (card, image_urls, metadata));
                            }
                        }
                    }

                    if *cancel_rx.borrow() {
                        cancelled = true;
                        break Ok(());
                    }

                    // Emit tool results in original call order and feed them to the next round.
                    delta_messages = Vec::with_capacity(done.tool_calls.len());
                    for tc in &done.tool_calls {
                        let (card, image_urls, metadata) = results_by_call_id
                            .remove(&tc.id)
                            .unwrap_or_else(|| {
                                (
                                    error_tool_card(tc, "Cancelled", "tool call cancelled".into()),
                                    Vec::new(),
                                    None,
                                )
                            });
                        if MAIN_ALLOWED_TOOLS.contains(&tc.name.as_str()) {
                            on_event(AgentEvent::ToolResult { card: card.clone() });
                            all_tool_cards.push(card.clone());
                        }
                        delta_messages.push(ConversationMessage {
                            role: Role::Tool as i32,
                            parts: vec![MessagePart {
                                part: Some(message_part::Part::ToolResult(ToolResultPart {
                                    id: card.call_id.clone(),
                                    name: card.name.clone(),
                                    content: card.content.clone(),
                                    is_error: card.is_error,
                                    image_urls: image_urls.clone(),
                                })),
                            }],
                            phase: String::new(),
                        });
                        pending_transcript.push(StoredMessage {
                            role: "tool".into(),
                            text: card.content,
                            reasoning: None,
                            tool_calls: Vec::new(),
                            tool_call_id: Some(card.call_id),
                            tool_name: Some(card.name),
                            is_error: card.is_error,
                            image_urls,
                            metadata,
                        });
                    }
                    // Any steers submitted while workers ran are drained at the top of the next
                    // `'turn_loop` iteration so both in-worker steers (with trunk notice) and
                    // late-arriving steers are appended cleanly right after the tool results.
                }
            }
        };

        if let Err(err) = loop_res {
            self.set_live_trunk_anchor(self.record.continuation_id.clone(), Vec::new());
            if let Some(ephemeral) = ephemeral_trunk_cont.take()
                && ephemeral != pre_turn_continuation
            {
                self.retire_ephemeral_continuation(ephemeral).await;
            }
            if capture_git_tree_oid(&self.config.repo_root) == pre_turn_tree {
                let _ = self.record.checkpoints.pop();
            } else {
                if let Some(cp) = self.record.checkpoints.last_mut() {
                    cp.uncommitted_modified_files = turn_merged_edits
                        .into_iter()
                        .map(|(path, op)| StoredFileEdit { path, op })
                        .collect();
                }
                self.record.updated_unix_ms = now_unix_ms();
                if let Ok((_, rev)) = self.store.save_session_delta(
                    &self.record,
                    self.persisted_revision.as_ref(),
                    pre_turn_transcript_len,
                    pre_turn_checkpoint_len,
                ) {
                    self.persisted_revision = Some(rev);
                }
            }
            self.touched_files = collect_record_verified_modified_paths(&self.record);
            return Err(err);
        }

        if cancelled {
            self.set_live_trunk_anchor(self.record.continuation_id.clone(), Vec::new());
            if let Some(ephemeral) = ephemeral_trunk_cont.take()
                && ephemeral != pre_turn_continuation
            {
                self.retire_ephemeral_continuation(ephemeral).await;
            }
            // Keep the pre-turn checkpoint on cancel only when an earlier modify round
            // actually altered files on disk so `/rewind` can undo those partial edits, and
            // persist the verified merged edit facts on that checkpoint so reopen retains them.
            if capture_git_tree_oid(&self.config.repo_root) == pre_turn_tree {
                let _ = self.record.checkpoints.pop();
            } else {
                if let Some(cp) = self.record.checkpoints.last_mut() {
                    cp.uncommitted_modified_files = turn_merged_edits
                        .into_iter()
                        .map(|(path, op)| StoredFileEdit { path, op })
                        .collect();
                }
                self.record.updated_unix_ms = now_unix_ms();
                let (_, rev) = self.store.save_session_delta(
                    &self.record,
                    self.persisted_revision.as_ref(),
                    pre_turn_transcript_len,
                    pre_turn_checkpoint_len,
                )?;
                self.persisted_revision = Some(rev);
            }
            self.touched_files = collect_record_verified_modified_paths(&self.record);
        } else {
            self.record.continuation_id = current_continuation_id.clone();
            self.record.transcript_fallback.extend(pending_transcript);
            self.record.git_tree_oid = capture_git_tree_oid(&self.config.repo_root);
            self.record.updated_unix_ms = now_unix_ms();
            self.last_prompt_tokens = last_prompt_tokens;
            let (_, rev) = self.store.save_session_delta(
                &self.record,
                self.persisted_revision.as_ref(),
                pre_turn_transcript_len,
                pre_turn_checkpoint_len,
            )?;
            self.persisted_revision = Some(rev);
            self.set_live_trunk_anchor(self.record.continuation_id.clone(), Vec::new());

            self.compact_if_needed(&cancel_rx, &mut on_event).await?;
        }

        Ok(TurnResult {
            text: final_text,
            reasoning: final_reasoning,
            continuation_id: self.record.continuation_id.clone(),
            finish_reason: final_finish_reason,
            prompt_tokens: last_prompt_tokens,
            reused_tokens: last_reused_tokens,
            output_tokens: total_output_tokens,
            tool_rounds,
            tool_cards: all_tool_cards,
            git_tree_oid: self.record.git_tree_oid.clone(),
            cancelled,
            denied_unsafe_action: denied_flag.load(Ordering::Acquire),
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_readonly_batch<F>(
        &mut self,
        kind: ForkKind,
        parent_continuation_id: &str,
        all_turn_calls: &[ToolCallPart],
        calls: Vec<(String, String)>,
        cancel_rx: &watch::Receiver<bool>,
        steer: Option<&SteerChannel>,
        initial_steer_cursor: u64,
        on_event: &mut F,
        approval: &dyn ApprovalHandler,
        denied_flag: Arc<AtomicBool>,
    ) -> Result<Vec<(String, ScoutResult, Vec<StoredCommandRecord>)>, HarnessError>
    where
        F: FnMut(AgentEvent),
    {
        debug_assert!(kind.is_read_only());
        let backend_label = self.workspace_backend.kind().label().to_owned();
        let supports_continue = self.supports_continue_final_message();
        let strict_tools_active = strict_tools_enabled(&self.capabilities);
        let role_name = if kind == ForkKind::Audit { "audit" } else { "scout" };
        let status_label = if kind == ForkKind::Audit {
            "ACTIVE READ-ONLY AUDIT TRANSACTION"
        } else {
            "ACTIVE READ-ONLY TRANSACTION"
        };
        let mut all_results = Vec::with_capacity(calls.len());

        // One batch: every call becomes its own concurrent fork off `parent_continuation_id`.
        for chunk in std::iter::once(calls.as_slice()) {
            let batch_terminate_baseline =
                steer.map_or(0, SteerChannel::worker_terminate_seq);
            let fork_id = format!("fork-{}", FORK_SEQ.fetch_add(1, Ordering::Relaxed));
            let labels: Vec<String> = chunk
                .iter()
                .enumerate()
                .map(|(i, (_, q))| format!("{role_name} {}: {}", i + 1, clamp_summary(q, 48)))
                .collect();
            on_event(AgentEvent::ForkStarted {
                fork_id: fork_id.clone(),
                kind,
                labels: labels.clone(),
                backend: backend_label.clone(),
            });

            let mut workspaces: Vec<BranchWorkspace> = Vec::with_capacity(chunk.len());
            for (i, _) in chunk.iter().enumerate() {
                workspaces.push(
                    self.workspace_backend
                        .create_branch(&self.config.repo_root, i as u32)?,
                );
            }

            let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<AgentEvent>();
            let mut futs = FuturesUnordered::new();

            for (idx, ((call_id, question), ws)) in
                chunk.iter().zip(workspaces.iter()).enumerate()
            {
                let label = labels[idx].clone();
                let vision_tools = self.capabilities.supports_vision;
                let callable_list = if vision_tools {
                    "`read`, `grep`, `view_image`, `shell`, `finish`"
                } else {
                    "`read`, `grep`, `shell`, `finish`"
                };
                let finish_call = if vision_tools {
                    "`finish(success: true, summary, pins, image_pins)`"
                } else {
                    "`finish(success: true, summary, pins)`"
                };
                let image_clause = if vision_tools {
                    " and optional `image_pins` (only for images the coordinator must see directly)"
                } else {
                    ""
                };
                let worker_user_prompt = if kind == ForkKind::Audit {
                    format!(
                        "[AUDIT — READ-ONLY REVIEW SUB-MISSION] You have ENTERED an isolated read-only audit workspace.\n\
Callable tools right now: {callable_list}.\n\
Unavailable tools here (will error if called): `scout`, `audit`, `modify`, `edit`, `write` (source tree is mounted read-only).\n\
\n\
The user's original prompt above is the overarching MAIN MISSION handled by the coordinator and later specialists—do NOT edit files, prototype fixes, or write scratch scripts here. You are executing ONE targeted read-only AUDIT SUB-MISSION for the coordinator: inspect the named files, symbols, or stages against the stated invariants or expected behavior and report concrete violations, root causes, and edge cases with exact `file:line` evidence plus targeted `pins`{image_clause}—never dump whole files verbatim. Run diagnostics or tests only when this audit sub-mission explicitly asks or strictly requires them to confirm a violation. As soon as your audit findings are complete, call {finish_call} immediately so the coordinator can act directly.\n\
\n\
[YOUR AUDIT SUB-MISSION]\n\
{question}"
                    )
                } else {
                    format!(
                        "[SCOUT — SUB-MISSION] You have ENTERED an isolated read-only scout workspace.\n\
Callable tools right now: {callable_list}.\n\
Unavailable tools here (will error if called): `scout`, `audit`, `modify`, `edit`, `write` (source tree is mounted read-only).\n\
\n\
The user's original prompt above is the overarching MAIN MISSION handled by the coordinator and later specialists—NOT your job to solve here. You are executing ONE specific read-only SUB-MISSION for the coordinator. A scout ALWAYS answers the coordinator's specific sub-mission rapidly, accurately, and completely while staying laser-focused on that sub-mission alone—never expanding scope to solve, prototype, or test fixes for the overarching main mission (run diagnostics or benchmarks only when this sub-mission explicitly asks for them or they are strictly essential to answer it). As soon as you have the exact facts answering your sub-mission, call {finish_call} immediately with a crisp, authoritative brief (exact file paths, symbols, types, signatures, invariants, line numbers, and requested outputs) plus targeted `pins`{image_clause} so the coordinator can move on.\n\
\n\
[YOUR SCOUT SUB-MISSION]\n\
{question}"
                    )
                };
                let (initial_deltas, require_exact_prefix_first_turn) = if all_turn_calls.is_empty()
                {
                    (vec![text_message(Role::User, &worker_user_prompt)], false)
                } else {
                    (
                        build_fork_activation_deltas(
                            all_turn_calls,
                            call_id,
                            question,
                            status_label,
                            &worker_user_prompt,
                        ),
                        true,
                    )
                };
                let authorizer = ScreenedAuthorizer {
                    screener: &self.screener,
                    capabilities: &self.capabilities,
                    approval,
                    approval_lock: self.approval_lock.clone(),
                    allow_session: self.allow_session.clone(),
                    denied_flag: denied_flag.clone(),
                };
                let max_image_bytes = effective_max_image_bytes(self.capabilities.max_image_bytes);
                let executor = ws
                    .tool_executor_readonly(self.store.logs_dir())
                    .with_max_image_bytes(max_image_bytes);
                let steer_guard = steer.map(|sc| sc.register_worker(initial_steer_cursor));
                let ctx = WorkerExecContext {
                    fork_id: fork_id.clone(),
                    worker_index: idx as u32,
                    label,
                    scope_brief: clamp_summary(question, 200),
                    kind,
                    parent_continuation_id: parent_continuation_id.to_owned(),
                    initial_deltas,
                    allowed_tools: scout_allowed_tools(&self.capabilities),
                    strict_tools_active,
                    require_exact_prefix_first_turn,
                    supports_continue_final_message: supports_continue,
                    sampling: None,
                    reasoning_effort: self.config.reasoning_effort.clone(),
                    client: self.client.clone(),
                    cancel_rx: cancel_rx.clone(),
                    steer: steer.cloned(),
                    steer_guard,
                    initial_steer_cursor,
                    worker_terminate_baseline: batch_terminate_baseline,
                    event_tx: ev_tx.clone(),
                };
                let cid = call_id.clone();
                let q = question.clone();
                futs.push(async move {
                    let out = run_single_worker(ctx, executor, authorizer).await;
                    (idx, cid, q, out)
                });
            }
            drop(ev_tx);

            let max_image_bytes = effective_max_image_bytes(self.capabilities.max_image_bytes);
            let mut indexed: Vec<Option<(String, ScoutResult, Vec<StoredCommandRecord>)>> =
                vec![None; chunk.len()];
            let mut succeeded = 0usize;
            loop {
                tokio::select! {
                    Some(ev) = ev_rx.recv() => {
                        on_event(ev);
                    }
                    Some((idx, call_id, question, outcome)) = futs.next() => {
                        let (success, summary, raw_pins, raw_image_pins, deleted, executed_commands) = match outcome {
                            WorkerRunOutcome::Finished(done) => (
                                done.ret.success,
                                done.ret.summary,
                                done.ret.pins,
                                done.ret.image_pins,
                                done.deleted_continuations,
                                done.executed_commands,
                            ),
                            WorkerRunOutcome::Cancelled { deleted_continuations } => (
                                false,
                                "cancelled".to_owned(),
                                Vec::new(),
                                Vec::new(),
                                deleted_continuations,
                                Vec::new(),
                            ),
                            WorkerRunOutcome::TerminatedByUser {
                                deleted_continuations,
                                executed_commands,
                            } => (
                                false,
                                "Worker terminated by user before completion.".to_owned(),
                                Vec::new(),
                                Vec::new(),
                                deleted_continuations,
                                executed_commands,
                            ),
                            WorkerRunOutcome::Failed {
                                message,
                                deleted_continuations,
                                executed_commands,
                            } => (
                                false,
                                format!("worker error: {message}"),
                                Vec::new(),
                                Vec::new(),
                                deleted_continuations,
                                executed_commands,
                            ),
                        };
                        if success {
                            succeeded += 1;
                        }
                        let hydrated = hydrate_pins(&self.config.repo_root, &raw_pins);
                        let hydrated_images = if self.capabilities.supports_vision {
                            hydrate_image_pins(&self.config.repo_root, &raw_image_pins, max_image_bytes)
                        } else {
                            Default::default()
                        };
                        let formatted = format_scout_output_with_images(
                            success,
                            &summary,
                            &hydrated.pins,
                            hydrated.dropped,
                            &hydrated_images.pins,
                            hydrated_images.dropped,
                        );
                        indexed[idx] = Some((
                            call_id,
                            ScoutResult {
                                question,
                                success,
                                summary,
                                pins: hydrated.pins,
                                dropped_pins: hydrated.dropped,
                                image_pins: hydrated_images.pins,
                                dropped_image_pins: hydrated_images.dropped,
                                deleted_continuations: deleted,
                                formatted,
                            },
                            executed_commands,
                        ));
                    }
                    else => break,
                }
            }
            while let Ok(ev) = ev_rx.try_recv() {
                on_event(ev);
            }
            drop(futs);
            drop(workspaces);

            let mut batch_summary_parts = Vec::new();
            for item in indexed.into_iter().flatten() {
                batch_summary_parts.push(clamp_summary(&item.1.summary, 80));
                all_results.push(item);
            }
            let batch_terminated =
                steer.is_some_and(|sc| sc.terminated_since(batch_terminate_baseline));
            let fork_summary = if *cancel_rx.borrow() {
                "cancelled".to_owned()
            } else if batch_terminated {
                "terminated by user".to_owned()
            } else {
                batch_summary_parts.join(" | ")
            };
            on_event(AgentEvent::ForkCompleted {
                fork_id,
                kind,
                succeeded: if *cancel_rx.borrow() || batch_terminated {
                    0
                } else {
                    succeeded
                },
                total: chunk.len(),
                winner_index: None,
                conflicts: Vec::new(),
                summary: fork_summary,
            });
        }

        Ok(all_results)
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_modify_batch<F>(
        &mut self,
        parent_continuation_id: &str,
        all_turn_calls: &[ToolCallPart],
        calls: Vec<(ToolCallPart, String)>,
        cancel_rx: &watch::Receiver<bool>,
        steer: Option<&SteerChannel>,
        initial_steer_cursor: u64,
        on_event: &mut F,
        approval: &dyn ApprovalHandler,
        denied_flag: Arc<AtomicBool>,
    ) -> Result<Vec<(ToolCard, Vec<String>, Option<StoredMessageMetadata>)>, HarnessError>
    where
        F: FnMut(AgentEvent),
    {
        let supports_continue = self.supports_continue_final_message();
        let strict_tools_active = strict_tools_enabled(&self.capabilities);
        let mut all_cards = Vec::with_capacity(calls.len());

        // One batch: every call becomes its own concurrent fork off `parent_continuation_id`.
        for chunk in std::iter::once(calls.as_slice()) {
            let batch_terminate_baseline =
                steer.map_or(0, SteerChannel::worker_terminate_seq);
            let started = Instant::now();
            let fork_id = format!("fork-{}", FORK_SEQ.fetch_add(1, Ordering::Relaxed));
            let labels: Vec<String> = chunk
                .iter()
                .enumerate()
                .map(|(i, (_, t))| format!("task {}: {}", i + 1, clamp_summary(t, 48)))
                .collect();
            let merge_labels: Vec<String> =
                (0..chunk.len()).map(|i| format!("task {}", i + 1)).collect();

            let mut workspaces: Vec<BranchWorkspace> = Vec::with_capacity(chunk.len());
            for (i, _) in chunk.iter().enumerate() {
                workspaces.push(
                    self.workspace_backend
                        .create_branch(&self.config.repo_root, i as u32)?,
                );
            }
            let backend_label = workspaces
                .first()
                .map(|w| w.backend_kind().label().to_owned())
                .unwrap_or_else(|| self.workspace_backend.kind().label().to_owned());

            on_event(AgentEvent::ForkStarted {
                fork_id: fork_id.clone(),
                kind: ForkKind::Modify,
                labels: labels.clone(),
                backend: backend_label,
            });

            let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<AgentEvent>();
            let mut futs = FuturesUnordered::new();

            for (idx, ((tc, task), ws)) in chunk.iter().zip(workspaces.iter()).enumerate() {
                let label = labels[idx].clone();
                let modify_user_prompt = if self.capabilities.supports_vision {
                    format!(
                        "[MODIFY — AUTONOMOUS BUILDER] You have ENTERED an isolated copy-on-write workspace.\n\
Callable tools right now: `read`, `grep`, `view_image`, `edit`, `write`, `shell`, `finish`.\n\
Unavailable tools here (will error if called): `scout`, `audit`, `modify`.\n\
\n\
You are an autonomous builder whom the coordinator trusts to own this assignment end-to-end: read the full source files or images you need, implement changes directly in the workspace (not scratch copies in /tmp), run focused verification confirming all required outputs and checks pass, and call `finish(success, summary, pins, image_pins)` promptly once verified with `success: true`, a crisp authoritative summary of changes/APIs/verification results, empty `pins` unless specific lines need attention, and optional `image_pins` only for final images the coordinator must see directly.\n\
\n\
[YOUR MODIFY ASSIGNMENT]\n\
{task}"
                    )
                } else {
                    format!(
                        "[MODIFY — AUTONOMOUS BUILDER] You have ENTERED an isolated copy-on-write workspace.\n\
Callable tools right now: `read`, `grep`, `edit`, `write`, `shell`, `finish`.\n\
Unavailable tools here (will error if called): `scout`, `audit`, `modify`.\n\
\n\
You are an autonomous builder whom the coordinator trusts to own this assignment end-to-end: read the full source files you need, implement changes directly in the workspace (not scratch copies in /tmp), run focused verification confirming all required outputs and checks pass, and call `finish(success, summary, pins)` promptly once verified with `success: true`, a crisp authoritative summary of changes/APIs/verification results, and empty `pins` unless specific lines need attention.\n\
\n\
[YOUR MODIFY ASSIGNMENT]\n\
{task}"
                    )
                };
                let initial_deltas = build_fork_activation_deltas(
                    all_turn_calls,
                    &tc.id,
                    task,
                    "ACTIVE EDIT TRANSACTION",
                    &modify_user_prompt,
                );
                let authorizer = ScreenedAuthorizer {
                    screener: &self.screener,
                    capabilities: &self.capabilities,
                    approval,
                    approval_lock: self.approval_lock.clone(),
                    allow_session: self.allow_session.clone(),
                    denied_flag: denied_flag.clone(),
                };
                let max_image_bytes = effective_max_image_bytes(self.capabilities.max_image_bytes);
                let executor = ws
                    .tool_executor(self.store.logs_dir())
                    .with_max_image_bytes(max_image_bytes);
                let steer_guard = steer.map(|sc| sc.register_worker(initial_steer_cursor));
                let ctx = WorkerExecContext {
                    fork_id: fork_id.clone(),
                    worker_index: idx as u32,
                    label,
                    scope_brief: clamp_summary(task, 200),
                    kind: ForkKind::Modify,
                    parent_continuation_id: parent_continuation_id.to_owned(),
                    initial_deltas,
                    allowed_tools: modify_allowed_tools(&self.capabilities),
                    strict_tools_active,
                    require_exact_prefix_first_turn: true,
                    supports_continue_final_message: supports_continue,
                    sampling: None,
                    reasoning_effort: self.config.reasoning_effort.clone(),
                    client: self.client.clone(),
                    cancel_rx: cancel_rx.clone(),
                    steer: steer.cloned(),
                    steer_guard,
                    initial_steer_cursor,
                    worker_terminate_baseline: batch_terminate_baseline,
                    event_tx: ev_tx.clone(),
                };
                futs.push(async move {
                    let out = run_single_worker(ctx, executor, authorizer).await;
                    (idx, out)
                });
            }
            drop(ev_tx);

            let mut outcomes: Vec<Option<WorkerRunOutcome>> = (0..chunk.len()).map(|_| None).collect();
            loop {
                tokio::select! {
                    Some(ev) = ev_rx.recv() => {
                        on_event(ev);
                    }
                    Some((idx, out)) = futs.next() => {
                        outcomes[idx] = Some(out);
                    }
                    else => break,
                }
            }
            while let Ok(ev) = ev_rx.try_recv() {
                on_event(ev);
            }
            drop(futs);

            // Atomic transactional rollback on cancel: drop every uncommitted CoW overlay without
            // merging any sibling edits that happened to finish before cancel arrived.
            if *cancel_rx.borrow() {
                drop(workspaces);
                on_event(AgentEvent::ForkCompleted {
                    fork_id,
                    kind: ForkKind::Modify,
                    succeeded: 0,
                    total: chunk.len(),
                    winner_index: None,
                    conflicts: Vec::new(),
                    summary: "cancelled (uncommitted edits discarded)".into(),
                });
                return Ok(all_cards);
            }

            // User-initiated worker termination (2nd `Esc` after a steer-interrupt): roll back
            // uncommitted CoW overlays atomically and return error tool results so the main
            // thread learns the worker was stopped and can act on the user's steer.
            if steer.is_some_and(|sc| sc.terminated_since(batch_terminate_baseline)) {
                drop(workspaces);
                let elapsed = started.elapsed().as_millis() as u64;
                on_event(AgentEvent::ForkCompleted {
                    fork_id,
                    kind: ForkKind::Modify,
                    succeeded: 0,
                    total: chunk.len(),
                    winner_index: None,
                    conflicts: Vec::new(),
                    summary: "terminated by user (uncommitted edits discarded)".into(),
                });
                for ((tc, _), out_opt) in chunk.iter().zip(outcomes.into_iter()) {
                    let executed_commands = match out_opt {
                        Some(WorkerRunOutcome::Finished(done)) => done.executed_commands,
                        Some(WorkerRunOutcome::TerminatedByUser { executed_commands, .. })
                        | Some(WorkerRunOutcome::Failed { executed_commands, .. }) => {
                            executed_commands
                        }
                        Some(WorkerRunOutcome::Cancelled { .. }) | None => Vec::new(),
                    };
                    let metadata = (!executed_commands.is_empty()).then_some(
                        StoredMessageMetadata {
                            modified_files: Vec::new(),
                            inspected_files: Vec::new(),
                            executed_commands,
                            compaction_handoff: None,
                        },
                    );
                    all_cards.push((
                        ToolCard {
                            call_id: tc.id.clone(),
                            name: tc.name.clone(),
                            arguments_json: tc.arguments_json.clone(),
                            summary: "terminated by user".into(),
                            content: "success: false\nSummary: Worker terminated by user before completion.\n\n[worker terminated by user; 0 file changes were applied to the repository]".into(),
                            is_error: true,
                            diff: None,
                            spill_log_path: None,
                            elapsed_ms: elapsed,
                        },
                        Vec::new(),
                        metadata,
                    ));
                }
                return Ok(all_cards);
            }

            // AND-join: merge ONLY workspaces whose worker reported `success == true`.
            struct ParsedModifyWorker {
                success: bool,
                summary: String,
                pins: Vec<CodePin>,
                image_pins: Vec<ImagePin>,
                executed_commands: Vec<StoredCommandRecord>,
            }
            let mut successful_indices: Vec<usize> = Vec::new();
            let mut parsed_workers: Vec<ParsedModifyWorker> = Vec::with_capacity(chunk.len());
            for (idx, out_opt) in outcomes.into_iter().enumerate() {
                let parsed = match out_opt {
                    Some(WorkerRunOutcome::Finished(done)) => ParsedModifyWorker {
                        success: done.ret.success,
                        summary: done.ret.summary,
                        pins: done.ret.pins,
                        image_pins: done.ret.image_pins,
                        executed_commands: done.executed_commands,
                    },
                    Some(WorkerRunOutcome::Cancelled { .. }) => ParsedModifyWorker {
                        success: false,
                        summary: "cancelled".to_owned(),
                        pins: Vec::new(),
                        image_pins: Vec::new(),
                        executed_commands: Vec::new(),
                    },
                    Some(WorkerRunOutcome::TerminatedByUser { executed_commands, .. }) => {
                        ParsedModifyWorker {
                            success: false,
                            summary: "Worker terminated by user before completion.".to_owned(),
                            pins: Vec::new(),
                            image_pins: Vec::new(),
                            executed_commands,
                        }
                    }
                    Some(WorkerRunOutcome::Failed {
                        message,
                        executed_commands,
                        ..
                    }) => ParsedModifyWorker {
                        success: false,
                        summary: format!("worker error: {message}"),
                        pins: Vec::new(),
                        image_pins: Vec::new(),
                        executed_commands,
                    },
                    None => ParsedModifyWorker {
                        success: false,
                        summary: "worker exited without result".to_owned(),
                        pins: Vec::new(),
                        image_pins: Vec::new(),
                        executed_commands: Vec::new(),
                    },
                };
                if parsed.success {
                    successful_indices.push(idx);
                }
                parsed_workers.push(parsed);
            }

            let merge_inputs: Vec<(String, &BranchWorkspace)> = successful_indices
                .iter()
                .map(|&idx| (merge_labels[idx].clone(), &workspaces[idx]))
                .collect();
            let merged = merge_workspaces_into_repo(&self.config.repo_root, &merge_inputs)?;
            let max_image_bytes = effective_max_image_bytes(self.capabilities.max_image_bytes);
            // Hydrate image pins before dropping overlays so gitignored screenshot outputs
            // (e.g. `tests/shots/*.png`) expand cleanly without needing tracked files.
            let hydrated_images_by_worker: Vec<_> = parsed_workers
                .iter()
                .enumerate()
                .map(|(idx, parsed)| {
                    if self.capabilities.supports_vision {
                        hydrate_image_pins_in_workspace(
                            &self.config.repo_root,
                            Some(workspaces[idx].upper_dir()),
                            &parsed.image_pins,
                            max_image_bytes,
                        )
                    } else {
                        Default::default()
                    }
                })
                .collect();
            drop(workspaces);

            for path in &merged.modified_paths {
                if let Some(canonical) = canonical_structured_path(path) {
                    self.touched_files.insert(canonical);
                }
            }

            let diff_section = format_diff_section(&merged.diff);
            let conflict_pins = hydrate_conflict_pins(&self.config.repo_root, &merged.conflicts);
            let conflicts_section = format_conflicts_section(&merged.conflicts, &conflict_pins);
            let conflict_paths: Vec<String> = merged
                .conflicts
                .iter()
                .map(|c| c.rel_path.clone())
                .collect();

            let mut primary_modified_edits: Option<Vec<StoredFileEdit>> = Some({
                let mut edits: Vec<StoredFileEdit> = merged
                    .diff
                    .files
                    .iter()
                    .map(|f| StoredFileEdit {
                        path: f.rel_path.clone(),
                        op: format!("modify (+{} -{})", f.added_lines, f.removed_lines),
                    })
                    .collect();
                let seen: HashSet<&str> = edits.iter().map(|e| e.path.as_str()).collect();
                let extra: Vec<StoredFileEdit> = merged
                    .modified_paths
                    .iter()
                    .filter(|p| !seen.contains(p.as_str()))
                    .map(|p| StoredFileEdit {
                        path: p.clone(),
                        op: "modify".into(),
                    })
                    .collect();
                edits.extend(extra);
                edits
            });

            let elapsed = started.elapsed().as_millis() as u64;
            let primary_success_idx = successful_indices.first().copied();

            for (idx, ((tc, _), (parsed, hydrated_images))) in chunk
                .iter()
                .zip(parsed_workers.into_iter().zip(hydrated_images_by_worker))
                .enumerate()
            {
                let ParsedModifyWorker {
                    success,
                    summary,
                    pins: raw_pins,
                    executed_commands,
                    ..
                } = parsed;
                let hydrated = hydrate_pins(&self.config.repo_root, &raw_pins);
                let mut content = format!("success: {success}\nSummary: {}", summary.trim());
                content.push_str(&format_pins_block(&hydrated.pins, hydrated.dropped));
                content.push_str(&format_image_pins_block(
                    &hydrated_images.pins,
                    hydrated_images.dropped,
                ));

                if success {
                    if primary_success_idx == Some(idx) {
                        content.push_str(&diff_section);
                        content.push_str(&conflicts_section);
                        if merged.git_promoted {
                            content.push_str(
                                "\n\nPersisted `.git/` metadata changes from the accepted worktree.",
                            );
                        }
                        if let Some(warn) = &merged.git_discarded_warning {
                            content.push_str(&format!("\n\nWarning: {warn}"));
                        }
                    } else if !merged.modified_paths.is_empty() {
                        content.push_str(&format!(
                            "\n\n[merged together with sibling modify task(s); changed files: {}]",
                            merged.modified_paths.join(", ")
                        ));
                    }
                } else {
                    content.push_str("\n\n[worker reported failure; 0 file changes were applied to the repository]");
                }

                let card_summary = if !success {
                    format!("failed: {}", clamp_summary(&summary, 56))
                } else if !conflict_paths.is_empty() {
                    format!(
                        "{} (merged with {} conflict(s))",
                        clamp_summary(&summary, 44),
                        conflict_paths.len()
                    )
                } else if primary_success_idx == Some(idx) && !merged.diff.is_empty() {
                    format!(
                        "{} (+{} -{})",
                        clamp_summary(&summary, 48),
                        merged.diff.total_added,
                        merged.diff.total_removed
                    )
                } else {
                    clamp_summary(&summary, 64)
                };
                let extra_pins = if success && primary_success_idx == Some(idx) {
                    conflict_pins.as_slice()
                } else {
                    &[]
                };
                let inspected_files =
                    collect_hydrated_pin_paths(&hydrated.pins, &hydrated_images.pins, extra_pins);
                let image_urls: Vec<String> = hydrated_images
                    .pins
                    .into_iter()
                    .map(|img| img.data_url)
                    .collect();
                // Store the merged edit list with exact diff stats once on the primary result;
                // sibling results keep their own executed commands and inspected pins.
                let modified_files = if success && primary_success_idx == Some(idx) {
                    primary_modified_edits.take().unwrap_or_default()
                } else {
                    Vec::new()
                };
                let meta = StoredMessageMetadata {
                    modified_files,
                    inspected_files,
                    executed_commands,
                    compaction_handoff: None,
                };
                let metadata = (!meta.is_empty()).then_some(meta);

                all_cards.push((
                    ToolCard {
                        call_id: tc.id.clone(),
                        name: tc.name.clone(),
                        arguments_json: tc.arguments_json.clone(),
                        summary: card_summary,
                        content,
                        is_error: !success,
                        diff: (primary_success_idx == Some(idx) && !merged.diff.is_empty())
                            .then(|| merged.diff.combined_diff.clone()),
                        spill_log_path: None,
                        elapsed_ms: elapsed,
                    },
                    image_urls,
                    metadata,
                ));
            }

            let fork_summary = if !conflict_paths.is_empty() {
                format!(
                    "merged {}/{} tasks (+{} -{}, conflicts: {})",
                    successful_indices.len(),
                    chunk.len(),
                    merged.diff.total_added,
                    merged.diff.total_removed,
                    conflict_paths.join(", ")
                )
            } else {
                format!(
                    "merged {}/{} tasks (+{} -{})",
                    successful_indices.len(),
                    chunk.len(),
                    merged.diff.total_added,
                    merged.diff.total_removed
                )
            };
            on_event(AgentEvent::ForkCompleted {
                fork_id,
                kind: ForkKind::Modify,
                succeeded: successful_indices.len(),
                total: chunk.len(),
                winner_index: None,
                conflicts: conflict_paths,
                summary: fork_summary,
            });
        }

        Ok(all_cards)
    }

    /// Finds the deepest live prefix checkpoint (`cp.transcript_len <= split_idx`) whose
    /// `prefix_fingerprint` and `model_id` match the active session and whose continuation is
    /// still held by the server.
    async fn find_live_partial_summary_parent(&self, split_idx: usize) -> Option<(String, usize)> {
        if self.record.model_id != self.capabilities.model_id {
            return None;
        }
        let current_fp = Self::prefix_fingerprint(&self.config, &self.capabilities);
        if self.record.prefix_fingerprint.as_deref() != Some(current_fp.as_str()) {
            return None;
        }
        let mut candidates: Vec<(usize, usize, String)> = self
            .record
            .checkpoints
            .iter()
            .enumerate()
            .filter_map(|(order, cp)| {
                if cp.transcript_len <= split_idx
                    && !cp.continuation_id.is_empty()
                    && cp.continuation_id != self.record.continuation_id
                    && cp.prefix_fingerprint.as_deref() == Some(current_fp.as_str())
                {
                    Some((cp.transcript_len, order, cp.continuation_id.clone()))
                } else {
                    None
                }
            })
            .collect();
        candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));

        let mut probed: HashSet<String> = HashSet::new();
        for (transcript_len, _, cont_id) in candidates {
            if !probed.insert(cont_id.clone()) {
                continue;
            }
            if self.client.get_continuation(cont_id.clone()).await.is_ok() {
                return Some((cont_id, transcript_len));
            }
        }
        None
    }

    async fn execute_compaction_pass(
        &self,
        split_idx: usize,
        before_tokens: u64,
        max_len: f64,
        cancel_rx: &watch::Receiver<bool>,
    ) -> Result<CompactionPassOutcome, HarnessError> {
        let evicted = &self.record.transcript_fallback[..split_idx];
        let retained = &self.record.transcript_fallback[split_idx..];
        let is_partial = !evicted.is_empty() && !retained.is_empty();

        // Extract deterministic evicted-step facts before summarizing so verified file edits,
        // reads, and command failures cannot be lost if the language model omits them.
        let mut ledger = extract_removed_step_ledger(evicted, retained, &self.touched_files);
        let uncommitted_edits = collect_checkpoint_uncommitted_edits(&self.record.checkpoints);
        if !uncommitted_edits.is_empty() {
            for entry in &mut ledger.modified_files {
                if entry.op == "modified"
                    && let Some(exact_op) = uncommitted_edits.get(&entry.path)
                {
                    entry.op = exact_op.clone();
                }
            }
        }
        let mut effective_touched_files = self.touched_files.clone();
        for edit in &ledger.modified_files {
            effective_touched_files.insert(edit.path.clone());
        }

        let schema_json = build_compaction_schema(&effective_touched_files);
        let compaction_prompt = if is_partial {
            format!(
                "Summarize our session so far (ONLY the earlier turns above; the most recent turns are retained verbatim separately) so a fresh continuation can resume without losing work.\n\n\
[OUTPUT FORMAT] Respond ONLY with a JSON value matching this exact JSON Schema (no Markdown fences or surrounding prose):\n{schema_json}"
            )
        } else {
            format!(
                "Summarize our session so far so a fresh continuation can resume without losing work.\n\n\
[OUTPUT FORMAT] Respond ONLY with a JSON value matching this exact JSON Schema (no Markdown fences or surrounding prose):\n{schema_json}"
            )
        };
        let strict_tools_active = strict_tools_enabled(&self.capabilities);
        let thinking_budget = clamp_compaction_thinking_budget(
            self.config.compaction_thinking_token_budget,
            self.capabilities.default_max_tokens,
        );
        let system_prompt = Self::main_system_prompt_text(&self.config, &self.capabilities);
        let session_tools = Self::session_tools(&self.capabilities);
        let known_cache_salt = self.record.known_cache_salt().map(str::to_owned);
        let replacement_cache_salt = known_cache_salt
            .clone()
            .unwrap_or_else(|| self.record.session_id.clone());
        let min_handoff_headroom = MAX_DETERMINISTIC_LEDGER_BYTES + 16 * 1024;

        // For partial compaction, prefer parenting off a live prefix checkpoint at or before
        // `split_idx`. An exact-prefix checkpoint (`parent_len == split_idx`) sets Helios's
        // `parent_prefix_tokens` to the full evicted prefix so cancelling an ephemeral summary
        // never evicts shared trunk checkpoints, and inherits the server's true cache salt even on
        // legacy forks with unknown `cache_salt`. When no live prefix checkpoint exists:
        // - If `cache_salt` is unknown (legacy fork), fall back to the parented full-history path
        //   instead of cold-replaying under a guessed salt.
        // - If `cache_salt` is known, disable `ephemeral_prefix_cache` on the parentless replay so
        //   cancellation cannot arm a zero-token abort boundary against shared trunk leaves (while
        //   normal completion still calls `delete_continuation_evicting` anchored at the trunk).
        let partial_parent = if is_partial {
            self.find_live_partial_summary_parent(split_idx).await
        } else {
            None
        };
        if is_partial && partial_parent.is_none() && known_cache_salt.is_none() {
            return Ok(CompactionPassOutcome::FallbackToFull(
                HarnessError::Session {
                    code: "unknown_cache_salt".into(),
                    message: "partial compaction requires a live prefix continuation or known cache_salt".into(),
                },
            ));
        }

        // Short-circuit known-oversized partial replay sides before cloning stored message
        // payloads (such as multi-megabyte data URLs) into protobuf frames.
        if is_partial {
            let evicted_payload_bytes = match &partial_parent {
                Some((_, parent_len)) => compaction_prompt
                    .len()
                    .saturating_add(stored_slice_payload_bytes(&evicted[*parent_len..])),
                None => system_prompt
                    .len()
                    .saturating_add(compaction_prompt.len())
                    .saturating_add(stored_slice_payload_bytes(evicted)),
            };
            if evicted_payload_bytes > MAX_GRPC_MESSAGE_BYTES {
                return Ok(CompactionPassOutcome::FallbackToFull(
                    HarnessError::Client(ClientError::Grpc(tonic::Status::out_of_range(format!(
                        "partial compaction summary payload ({evicted_payload_bytes} bytes) exceeds gRPC limit ({MAX_GRPC_MESSAGE_BYTES} bytes)"
                    )))),
                ));
            }
            let retained_payload_bytes = system_prompt
                .len()
                .saturating_add(stored_slice_payload_bytes(retained));
            if retained_payload_bytes.saturating_add(min_handoff_headroom) > MAX_GRPC_MESSAGE_BYTES
            {
                return Ok(CompactionPassOutcome::FallbackToFull(
                    HarnessError::Client(ClientError::Grpc(tonic::Status::out_of_range(format!(
                        "partial compaction retained payload ({retained_payload_bytes} bytes) exceeds gRPC limit ({MAX_GRPC_MESSAGE_BYTES} bytes)"
                    )))),
                ));
            }
        }

        let build_start_event = |budget: Option<u32>| {
            let constraint = strict_tools_active
                .then(|| build_compaction_answer_constraint(&effective_touched_files));
            let tool_choice = strict_tools_active.then(|| allowed_tool_choice(&[], false));
            if is_partial {
                if let Some((parent_id, parent_len)) = &partial_parent {
                    let delta_evicted = &evicted[*parent_len..];
                    let mut msgs = Vec::with_capacity(delta_evicted.len() + 1);
                    for stored in delta_evicted {
                        msgs.push(stored_to_proto_message(stored));
                    }
                    msgs.push(text_message(Role::User, &compaction_prompt));
                    self.build_start_turn_event(
                        parent_id,
                        msgs,
                        tool_choice,
                        false,
                        constraint,
                        None,
                        String::new(),
                        false,
                        SingleTurnOverrides {
                            tools: Vec::new(),
                            cache_salt: String::new(),
                            thinking_token_budget: budget,
                            // Only arm Helios's abort branch eviction when `parent_id` covers the
                            // entire evicted prefix; otherwise a cancelled summary could evict a
                            // shared trunk leaf lying between `parent_len` and `split_idx`.
                            ephemeral_prefix_cache: *parent_len == split_idx,
                        },
                    )
                } else {
                    let mut msgs = Vec::with_capacity(evicted.len() + 2);
                    msgs.push(text_message(Role::System, &system_prompt));
                    for stored in evicted {
                        msgs.push(stored_to_proto_message(stored));
                    }
                    msgs.push(text_message(Role::User, &compaction_prompt));
                    self.build_start_turn_event(
                        "",
                        msgs,
                        tool_choice,
                        false,
                        constraint,
                        None,
                        String::new(),
                        false,
                        SingleTurnOverrides {
                            tools: session_tools.clone(),
                            cache_salt: known_cache_salt.clone().unwrap_or_default(),
                            thinking_token_budget: budget,
                            // Parentless replay has `parent_prefix_tokens = 0` in Helios; leaving
                            // `ephemeral_prefix_cache` false avoids abort-time branch eviction from
                            // token 0 against shared trunk leaves, while completed summaries still
                            // run `delete_continuation_evicting` anchored at the trunk.
                            ephemeral_prefix_cache: false,
                        },
                    )
                }
            } else {
                self.build_start_turn_event(
                    &self.record.continuation_id,
                    vec![text_message(Role::User, &compaction_prompt)],
                    tool_choice,
                    false,
                    constraint,
                    None,
                    String::new(),
                    false,
                    SingleTurnOverrides {
                        tools: Vec::new(),
                        cache_salt: String::new(),
                        thinking_token_budget: budget,
                        ephemeral_prefix_cache: true,
                    },
                )
            }
        };

        let start_event = build_start_event(thinking_budget);

        // Verify exact encoded protobuf lengths at the transport boundary before sending a partial
        // compaction replay over gRPC, measuring the same outbound event that will be transmitted.
        let mut cached_retained_proto: Option<Vec<ConversationMessage>> = None;
        if is_partial {
            let start_event_len = start_event.encoded_len();
            if start_event_len > MAX_GRPC_MESSAGE_BYTES {
                return Ok(CompactionPassOutcome::FallbackToFull(
                    HarnessError::Client(ClientError::Grpc(tonic::Status::out_of_range(format!(
                        "partial compaction summary replay ({start_event_len} bytes) exceeds gRPC limit ({MAX_GRPC_MESSAGE_BYTES} bytes)"
                    )))),
                ));
            }

            let mut retained_probe = Vec::with_capacity(1 + retained.len());
            retained_probe.push(text_message(Role::System, &system_prompt));
            for stored in retained {
                retained_probe.push(stored_to_proto_message(stored));
            }
            let probe_create = CreateContinuationRequest {
                messages: retained_probe,
                tools: session_tools.clone(),
                core_parameters: BTreeMap::new().into_iter().collect(),
                cache_salt: replacement_cache_salt.clone(),
                prefill: true,
                reasoning_effort: self.config.reasoning_effort.clone(),
            };
            let retained_req_len = probe_create.encoded_len();
            // Reserve space for the forthcoming summary handoff plus deterministic ledger so we
            // skip an unusable partial summary LLM call before sending it.
            if retained_req_len.saturating_add(min_handoff_headroom) > MAX_GRPC_MESSAGE_BYTES {
                return Ok(CompactionPassOutcome::FallbackToFull(
                    HarnessError::Client(ClientError::Grpc(tonic::Status::out_of_range(format!(
                        "partial compaction retained replay ({retained_req_len} bytes) exceeds gRPC limit ({MAX_GRPC_MESSAGE_BYTES} bytes)"
                    )))),
                ));
            }
            let mut probe_msgs = probe_create.messages;
            if !probe_msgs.is_empty() {
                probe_msgs.remove(0);
            }
            cached_retained_proto = Some(probe_msgs);
        }

        let first_attempt = self
            .stream_start_turn_event(start_event, cancel_rx, None, &mut |_| {}, false)
            .await;

        let turn_result = match first_attempt {
            Ok(outcome) => Ok(outcome),
            Err(HarnessError::Session {
                ref code,
                ref message,
            }) if thinking_budget.is_some()
                && matches!(code.as_str(), "invalid_argument" | "internal")
                && message.contains("thinking_token_budget") =>
            {
                let retry_event = build_start_event(None);
                self.stream_start_turn_event(retry_event, cancel_rx, None, &mut |_| {}, false)
                    .await
            }
            Err(err) => Err(err),
        };

        let outcome = match turn_result {
            Ok(outcome) => outcome,
            Err(err)
                if is_partial
                    && (is_partial_fallback_error(&err)
                        || (partial_parent.is_some()
                            && matches!(
                                &err,
                                HarnessError::Session { code, .. } if code == "not_found"
                            ))) =>
            {
                return Ok(CompactionPassOutcome::FallbackToFull(err));
            }
            Err(HarnessError::Session { code, message })
                if !is_partial && code == "context_length_exceeded" =>
            {
                return Ok(CompactionPassOutcome::ContextExceeded { message });
            }
            Err(err) => return Err(err),
        };

        let SingleTurnOutcome::Completed(done) = outcome else {
            return Ok(CompactionPassOutcome::Cancelled);
        };
        if !done.continuation_id.is_empty() {
            let _ = self
                .client
                .delete_continuation_evicting(
                    done.continuation_id,
                    self.record.continuation_id.clone(),
                )
                .await;
        }
        if !done.tool_calls.is_empty()
            || !is_usable_compaction_summary(&done.text, &done.finish_reason)
        {
            let finish_reason = if !done.tool_calls.is_empty() && done.finish_reason != "tool_calls"
            {
                format!("{}+tool_calls", done.finish_reason)
            } else {
                done.finish_reason
            };
            return Ok(CompactionPassOutcome::UnusableSummary { finish_reason });
        }

        let handoff = format_compaction_handoff_with_ledger(
            &done.text,
            &effective_touched_files,
            (!ledger.is_empty()).then_some(&ledger),
        );

        let build_create_request = |handoff_text: &str, retained_proto: Option<Vec<ConversationMessage>>| {
            let mut fresh_messages = Vec::with_capacity(2 + retained.len());
            fresh_messages.push(text_message(Role::System, &system_prompt));
            fresh_messages.push(text_message(Role::User, handoff_text));
            if let Some(cached) = retained_proto {
                fresh_messages.extend(cached);
            } else {
                for stored in retained {
                    fresh_messages.push(stored_to_proto_message(stored));
                }
            }
            CreateContinuationRequest {
                messages: fresh_messages,
                tools: session_tools.clone(),
                core_parameters: BTreeMap::new().into_iter().collect(),
                cache_salt: replacement_cache_salt.clone(),
                prefill: true,
                reasoning_effort: self.config.reasoning_effort.clone(),
            }
        };

        let fresh_request = build_create_request(&handoff, cached_retained_proto.take());
        if is_partial && fresh_request.encoded_len() > MAX_GRPC_MESSAGE_BYTES {
            return Ok(CompactionPassOutcome::FallbackToFull(
                HarnessError::Client(ClientError::Grpc(tonic::Status::out_of_range(format!(
                    "partial compaction create request ({} bytes) exceeds gRPC limit ({MAX_GRPC_MESSAGE_BYTES} bytes)",
                    fresh_request.encoded_len()
                )))),
            ));
        }

        let fresh = match self.client.create_continuation(fresh_request).await {
            Ok(fresh) => fresh,
            Err(ClientError::Grpc(status))
                if is_partial
                    && (status.code() == tonic::Code::OutOfRange
                        || is_context_length_status(&status)) =>
            {
                return Ok(CompactionPassOutcome::FallbackToFull(
                    HarnessError::Client(ClientError::Grpc(status)),
                ));
            }
            Err(ClientError::Grpc(status)) if !is_partial && is_context_length_status(&status) => {
                if ledger.is_empty() {
                    return Ok(CompactionPassOutcome::ContextExceeded {
                        message: status.message().to_owned(),
                    });
                }
                let trimmed_handoff = format_compaction_handoff_with_ledger(
                    &done.text,
                    &effective_touched_files,
                    None,
                );
                return match self
                    .client
                    .create_continuation(build_create_request(&trimmed_handoff, None))
                    .await
                {
                    Ok(trimmed_fresh) => Ok(CompactionPassOutcome::Created {
                        handoff: trimmed_handoff,
                        ledger,
                        fresh: trimmed_fresh,
                    }),
                    Err(ClientError::Grpc(retry_status))
                        if is_context_length_status(&retry_status) =>
                    {
                        Ok(CompactionPassOutcome::ContextExceeded {
                            message: retry_status.message().to_owned(),
                        })
                    }
                    Err(err) => Err(err.into()),
                };
            }
            Err(err) => return Err(err.into()),
        };

        let has_headroom = |tokens: u64| {
            tokens < before_tokens
                && (tokens as f64) / max_len < self.config.compaction_threshold
        };
        if !is_partial && !ledger.is_empty() && !has_headroom(fresh.consumed_tokens) {
            // The deterministic ledger appended up to 2,400 bytes after summarization; retry the
            // full-history continuation once without the rendered ledger text so a tight context
            // window can still reclaim headroom when the summary itself fits.
            let _ = self
                .client
                .delete_continuation_evicting(
                    fresh.continuation_id,
                    self.record.continuation_id.clone(),
                )
                .await;
            let trimmed_handoff =
                format_compaction_handoff_with_ledger(&done.text, &effective_touched_files, None);
            return match self
                .client
                .create_continuation(build_create_request(&trimmed_handoff, None))
                .await
            {
                Ok(trimmed_fresh) => Ok(CompactionPassOutcome::Created {
                    handoff: trimmed_handoff,
                    ledger,
                    fresh: trimmed_fresh,
                }),
                Err(ClientError::Grpc(retry_status))
                    if is_context_length_status(&retry_status) =>
                {
                    Ok(CompactionPassOutcome::ContextExceeded {
                        message: retry_status.message().to_owned(),
                    })
                }
                Err(err) => Err(err.into()),
            };
        }

        Ok(CompactionPassOutcome::Created {
            handoff,
            ledger,
            fresh,
        })
    }

    async fn compact_if_needed<F>(
        &mut self,
        cancel_rx: &watch::Receiver<bool>,
        on_event: &mut F,
    ) -> Result<(), HarnessError>
    where
        F: FnMut(AgentEvent),
    {
        let max_len = self.capabilities.max_model_len as f64;
        if max_len <= 0.0 || self.config.compaction_threshold <= 0.0 {
            return Ok(());
        }
        let ratio = (self.last_prompt_tokens as f64) / max_len;
        if ratio < self.config.compaction_threshold {
            return Ok(());
        }
        let before_tokens = self.last_prompt_tokens;
        let has_headroom = |tokens: u64| {
            tokens < before_tokens
                && (tokens as f64) / max_len < self.config.compaction_threshold
        };

        let initial_split_idx = split_compaction_transcript(
            &self.record.transcript_fallback,
            self.config.compaction_keep_recent_ratio,
        );
        let initial_is_partial =
            initial_split_idx > 0 && initial_split_idx < self.record.transcript_fallback.len();

        let partial_selected = if initial_is_partial {
            match self
                .execute_compaction_pass(initial_split_idx, before_tokens, max_len, cancel_rx)
                .await?
            {
                CompactionPassOutcome::Cancelled => return Ok(()),
                CompactionPassOutcome::Created {
                    handoff,
                    ledger,
                    fresh,
                } if has_headroom(fresh.consumed_tokens) => {
                    Some((initial_split_idx, handoff, ledger, fresh))
                }
                CompactionPassOutcome::Created { fresh, .. } => {
                    // Partial compaction did not reclaim enough headroom below
                    // `compaction_threshold` (or grew the continuation); evict the discarded
                    // partial continuation and fall back to full-history compaction.
                    let _ = self
                        .client
                        .delete_continuation_evicting(
                            fresh.continuation_id,
                            self.record.continuation_id.clone(),
                        )
                        .await;
                    None
                }
                CompactionPassOutcome::FallbackToFull(_)
                | CompactionPassOutcome::UnusableSummary { .. }
                | CompactionPassOutcome::ContextExceeded { .. } => None,
            }
        } else {
            None
        };

        let (split_idx, handoff, ledger, fresh) = match partial_selected {
            Some(selected) => selected,
            None => {
                let full_split = self.record.transcript_fallback.len();
                match self
                    .execute_compaction_pass(full_split, before_tokens, max_len, cancel_rx)
                    .await?
                {
                    CompactionPassOutcome::Cancelled => return Ok(()),
                    CompactionPassOutcome::Created {
                        handoff,
                        ledger,
                        fresh,
                    } if has_headroom(fresh.consumed_tokens) => {
                        (full_split, handoff, ledger, fresh)
                    }
                    CompactionPassOutcome::Created { fresh, .. } => {
                        let _ = self
                            .client
                            .delete_continuation_evicting(
                                fresh.continuation_id,
                                self.record.continuation_id.clone(),
                            )
                            .await;
                        on_event(AgentEvent::Warning {
                            message: format!(
                                "Context compaction skipped: compacted continuation ({} tokens) did not reclaim headroom below {} tokens and {:.0}% threshold; preserving existing session history.",
                                fresh.consumed_tokens,
                                before_tokens,
                                self.config.compaction_threshold * 100.0
                            ),
                        });
                        return Ok(());
                    }
                    CompactionPassOutcome::UnusableSummary { finish_reason } => {
                        on_event(AgentEvent::Warning {
                            message: format!(
                                "Context compaction skipped: summarization returned an unusable summary (finish_reason={finish_reason}); preserving existing session history."
                            ),
                        });
                        return Ok(());
                    }
                    CompactionPassOutcome::ContextExceeded { message } => {
                        on_event(AgentEvent::Warning {
                            message: format!(
                                "Context compaction skipped: compaction exceeded model context ({message}); preserving existing session history."
                            ),
                        });
                        return Ok(());
                    }
                    CompactionPassOutcome::FallbackToFull(err) => return Err(err),
                }
            }
        };

        let retained_owned = self.record.transcript_fallback.split_off(split_idx);
        let replacement_cache_salt = self
            .record
            .known_cache_salt()
            .map(str::to_owned)
            .unwrap_or_else(|| self.record.session_id.clone());
        self.record.continuation_id = fresh.continuation_id;
        self.record.model_id = self.capabilities.model_id.clone();
        self.record.prefix_fingerprint = Some(Self::prefix_fingerprint(
            &self.config,
            &self.capabilities,
        ));
        self.record.cache_salt = Some(replacement_cache_salt);
        let mut new_transcript = Vec::with_capacity(1 + retained_owned.len());
        new_transcript.push(StoredMessage {
            role: "user".into(),
            text: handoff,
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
                compaction_handoff: Some(ledger.to_stored()),
            }),
        });
        new_transcript.extend(retained_owned);
        self.record.transcript_fallback = new_transcript;
        // Pre-compaction checkpoints reference the discarded transcript layout and cannot safely
        // replay against the compacted transcript.
        self.record.checkpoints.clear();
        self.touched_files = collect_record_verified_modified_paths(&self.record);
        self.record.updated_unix_ms = now_unix_ms();
        self.last_prompt_tokens = fresh.consumed_tokens;
        let (_, rev) = self.store.save_session_with_revision(&self.record)?;
        self.persisted_revision = Some(rev);
        self.set_live_trunk_anchor(self.record.continuation_id.clone(), Vec::new());

        on_event(AgentEvent::ContextCompacted {
            before_tokens,
            after_tokens: fresh.consumed_tokens,
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_start_turn_event(
        &self,
        parent_continuation_id: &str,
        delta_messages: Vec<ConversationMessage>,
        tool_choice: Option<ToolChoice>,
        parallel_tool_calls: bool,
        answer_constraint: Option<AnswerConstraint>,
        sampling: Option<SamplingConfig>,
        continue_final_message: String,
        require_exact_prefix: bool,
        overrides: SingleTurnOverrides,
    ) -> SessionClientEvent {
        SessionClientEvent {
            event: Some(session_client_event::Event::Start(StartTurn {
                parent_continuation_id: parent_continuation_id.to_owned(),
                delta_messages,
                tools: overrides.tools,
                tool_choice,
                parallel_tool_calls,
                answer_constraint,
                sampling,
                core_parameters: BTreeMap::new().into_iter().collect(),
                cache_salt: overrides.cache_salt,
                continue_final_message,
                max_output_tokens: None,
                thinking_token_budget: overrides.thinking_token_budget,
                require_exact_prefix,
                reasoning_effort: self.config.reasoning_effort.clone(),
                ephemeral_prefix_cache: overrides.ephemeral_prefix_cache,
            })),
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn stream_single_turn<F>(
        &self,
        parent_continuation_id: &str,
        delta_messages: Vec<ConversationMessage>,
        tool_choice: Option<ToolChoice>,
        parallel_tool_calls: bool,
        answer_constraint: Option<AnswerConstraint>,
        sampling: Option<SamplingConfig>,
        continue_final_message: String,
        require_exact_prefix: bool,
        overrides: SingleTurnOverrides,
        cancel_rx: &watch::Receiver<bool>,
        steer: Option<(&SteerChannel, u64)>,
        on_event: &mut F,
        emit_events: bool,
    ) -> Result<SingleTurnOutcome, HarnessError>
    where
        F: FnMut(AgentEvent),
    {
        let start_event = self.build_start_turn_event(
            parent_continuation_id,
            delta_messages,
            tool_choice,
            parallel_tool_calls,
            answer_constraint,
            sampling,
            continue_final_message,
            require_exact_prefix,
            overrides,
        );
        self.stream_start_turn_event(start_event, cancel_rx, steer, on_event, emit_events)
            .await
    }

    async fn stream_start_turn_event<F>(
        &self,
        start_event: SessionClientEvent,
        cancel_rx: &watch::Receiver<bool>,
        steer: Option<(&SteerChannel, u64)>,
        on_event: &mut F,
        emit_events: bool,
    ) -> Result<SingleTurnOutcome, HarnessError>
    where
        F: FnMut(AgentEvent),
    {
        let (tx, rx) = mpsc::channel::<SessionClientEvent>(8);
        tx.send(start_event)
            .await
            .map_err(|_| HarnessError::StreamClosedEarly)?;
        let mut server_stream = self.client.session(ReceiverStream::new(rx)).await?;

        let mut cancel_watch = cancel_rx.clone();
        let mut loop_guard = LoopGuard::new();
        let mut text = String::new();
        let mut reasoning = String::new();
        let mut parent_prefix_tokens: u64 = 0;
        let mut pending_calls: BTreeMap<u32, PendingToolCall> = BTreeMap::new();
        let mut completed_calls: Vec<(u32, ToolCallPart)> = Vec::new();

        loop {
            let next_msg = tokio::select! {
                biased;
                _ = async {
                    while !*cancel_watch.borrow() {
                        if cancel_watch.changed().await.is_err() {
                            std::future::pending::<()>().await;
                        }
                    }
                } => {
                    let _ = tx.send(SessionClientEvent {
                        event: Some(session_client_event::Event::Cancel(CancelTurn {})),
                    }).await;
                    drop(tx);
                    let _ = tokio::time::timeout(
                        std::time::Duration::from_millis(50),
                        server_stream.message(),
                    ).await;
                    return Ok(SingleTurnOutcome::Cancelled);
                }
                _ = async {
                    match steer {
                        Some((sc, cursor)) => sc.wait_for_steer(cursor).await,
                        None => std::future::pending::<()>().await,
                    }
                } => {
                    let _ = tx.send(SessionClientEvent {
                        event: Some(session_client_event::Event::Cancel(CancelTurn {})),
                    }).await;
                    drop(tx);
                    let _ = tokio::time::timeout(
                        std::time::Duration::from_millis(50),
                        server_stream.message(),
                    ).await;
                    return Ok(SingleTurnOutcome::Steered);
                }
                msg = server_stream.message() => msg.map_err(ClientError::Grpc)?,
            };

            let Some(msg) = next_msg else {
                return Err(HarnessError::StreamClosedEarly);
            };
            let Some(ev) = msg.event else {
                continue;
            };
            match ev {
                session_server_event::Event::Started(s) => {
                    parent_prefix_tokens = s.parent_prefix_tokens;
                    if emit_events {
                        on_event(AgentEvent::TurnStarted {
                            turn_id: s.turn_id,
                            prompt_tokens: s.prompt_tokens,
                            reused_tokens: s.reused_tokens,
                            parent_prefix_tokens: s.parent_prefix_tokens,
                            speculative_grammar_active: s.speculative_grammar_active,
                        });
                    }
                }
                session_server_event::Event::ReasoningDelta(r) => {
                    reasoning.push_str(&r.text);
                    if emit_events {
                        on_event(AgentEvent::ReasoningDelta {
                            text: r.text.clone(),
                        });
                    }
                    if let Some(detection) = loop_guard.push_reasoning(&r.text) {
                        let _ = tx
                            .send(SessionClientEvent {
                                event: Some(session_client_event::Event::Cancel(CancelTurn {})),
                            })
                            .await;
                        let clean_reasoning = detection.pre_loop_prefix.clone();
                        return Ok(SingleTurnOutcome::LoopDetected {
                            detection,
                            clean_reasoning,
                        });
                    }
                }
                session_server_event::Event::TextDelta(t) => {
                    text.push_str(&t.text);
                    if emit_events {
                        on_event(AgentEvent::TextDelta {
                            text: t.text.clone(),
                        });
                    }
                    if let Some(detection) = loop_guard.push_text(&t.text) {
                        let _ = tx
                            .send(SessionClientEvent {
                                event: Some(session_client_event::Event::Cancel(CancelTurn {})),
                            })
                            .await;
                        let clean_reasoning = loop_guard.reasoning().to_owned();
                        return Ok(SingleTurnOutcome::LoopDetected {
                            detection,
                            clean_reasoning,
                        });
                    }
                }
                session_server_event::Event::ToolCallDelta(tc) => {
                    let entry = pending_calls.entry(tc.call_index).or_default();
                    if !tc.id.is_empty() {
                        entry.id = tc.id.clone();
                    }
                    if !tc.name.is_empty() {
                        entry.name = tc.name.clone();
                    }
                    if !tc.arguments_delta.is_empty() {
                        entry.arguments.push_str(&tc.arguments_delta);
                        if let Some(detection) = loop_guard.push_tool_args(
                            tc.call_index,
                            &entry.name,
                            &tc.arguments_delta,
                        ) {
                            let _ = tx
                                .send(SessionClientEvent {
                                    event: Some(session_client_event::Event::Cancel(CancelTurn {})),
                                })
                                .await;
                            let clean_reasoning = loop_guard.reasoning().to_owned();
                            return Ok(SingleTurnOutcome::LoopDetected {
                                detection,
                                clean_reasoning,
                            });
                        }
                    }
                    if tc.completed {
                        let args = if !tc.arguments_json.is_empty() {
                            tc.arguments_json.clone()
                        } else {
                            entry.arguments.clone()
                        };
                        let id = if !entry.id.is_empty() {
                            entry.id.clone()
                        } else {
                            format!("call-{}", tc.call_index)
                        };
                        let name = entry.name.clone();
                        if emit_events && MAIN_ALLOWED_TOOLS.contains(&name.as_str()) {
                            on_event(AgentEvent::ToolCall {
                                call_id: id.clone(),
                                name: name.clone(),
                                arguments_json: args.clone(),
                            });
                        }
                        completed_calls.push((
                            tc.call_index,
                            ToolCallPart {
                                id,
                                name,
                                arguments_json: args,
                            },
                        ));
                    }
                }
                session_server_event::Event::Completed(done) => {
                    let cont_id = done
                        .continuation
                        .as_ref()
                        .map(|c| c.continuation_id.clone())
                        .unwrap_or_default();
                    if emit_events {
                        on_event(AgentEvent::TurnCompleted {
                            continuation_id: cont_id.clone(),
                            finish_reason: done.finish_reason.clone(),
                            prompt_tokens: done.prompt_tokens,
                            reused_tokens: done.reused_tokens,
                            output_tokens: done.output_tokens,
                            ttft_ms: done.ttft_ms,
                            elapsed_ms: done.elapsed_ms,
                        });
                    }
                    completed_calls.sort_by_key(|(idx, _)| *idx);
                    let tool_calls = completed_calls.into_iter().map(|(_, tc)| tc).collect();
                    return Ok(SingleTurnOutcome::Completed(SingleTurnCompleted {
                        continuation_id: cont_id,
                        finish_reason: done.finish_reason,
                        prompt_tokens: done.prompt_tokens,
                        reused_tokens: done.reused_tokens,
                        parent_prefix_tokens,
                        output_tokens: done.output_tokens,
                        text,
                        reasoning,
                        tool_calls,
                    }));
                }
                session_server_event::Event::Error(err) => {
                    return Err(HarnessError::Session {
                        code: err.code,
                        message: err.message,
                    });
                }
            }
        }
    }
}

#[derive(Default)]
struct SingleTurnOverrides {
    tools: Vec<ToolDefinition>,
    cache_salt: String,
    thinking_token_budget: Option<u32>,
    ephemeral_prefix_cache: bool,
}

fn is_partial_fallback_error(err: &HarnessError) -> bool {
    match err {
        HarnessError::Session { code, .. } => code == "context_length_exceeded",
        HarnessError::Client(ClientError::Grpc(status)) => {
            status.code() == tonic::Code::OutOfRange
        }
        // When a partial replay `StartTurn` exceeds a server's `max_decoding_message_size` below
        // `MAX_GRPC_MESSAGE_BYTES` (for example Helios's 16 MiB floor), the server terminates the
        // bidi stream on inbound decode failure before sending `TurnStarted`, surfacing as
        // `StreamClosedEarly`. Retrying once with the tiny parented full-history `StartTurn`
        // recovers transparently while still propagating a real server outage.
        HarnessError::StreamClosedEarly => true,
        _ => false,
    }
}

fn is_context_length_status(status: &tonic::Status) -> bool {
    if status.code() != tonic::Code::InvalidArgument {
        return false;
    }
    let msg = status.message().to_ascii_lowercase();
    msg.contains("context")
        || msg.contains("writable kv pages")
        || msg.contains("prepared storage")
        || msg.contains("prompt too long")
        || msg.contains("exceeds max")
}

fn stored_slice_payload_bytes(messages: &[StoredMessage]) -> usize {
    messages
        .iter()
        .map(|msg| {
            let mut bytes = msg.text.len();
            if let Some(reasoning) = &msg.reasoning {
                bytes = bytes.saturating_add(reasoning.len());
            }
            for tc in &msg.tool_calls {
                bytes = bytes
                    .saturating_add(tc.id.len())
                    .saturating_add(tc.name.len())
                    .saturating_add(tc.arguments_json.len());
            }
            if let Some(id) = &msg.tool_call_id {
                bytes = bytes.saturating_add(id.len());
            }
            if let Some(name) = &msg.tool_name {
                bytes = bytes.saturating_add(name.len());
            }
            for url in &msg.image_urls {
                bytes = bytes.saturating_add(url.len());
            }
            bytes
        })
        .fold(0usize, usize::saturating_add)
}

fn collect_hydrated_pin_paths(
    pins: &[HydratedPin],
    image_pins: &[HydratedImagePin],
    extra_pins: &[HydratedPin],
) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out = Vec::new();
    for pin in pins.iter().chain(extra_pins.iter()) {
        if let Some(path) = canonical_structured_path(&pin.path)
            && seen.insert(path.clone())
        {
            out.push(path);
        }
    }
    for img in image_pins {
        if let Some(path) = canonical_structured_path(&img.path)
            && seen.insert(path.clone())
        {
            out.push(path);
        }
    }
    out
}

enum CompactionPassOutcome {
    Cancelled,
    Created {
        handoff: String,
        ledger: RemovedStepLedger,
        fresh: proto::ContinuationInfo,
    },
    FallbackToFull(HarnessError),
    UnusableSummary {
        finish_reason: String,
    },
    ContextExceeded {
        message: String,
    },
}

struct SingleTurnCompleted {
    continuation_id: String,
    finish_reason: String,
    prompt_tokens: u64,
    reused_tokens: u64,
    parent_prefix_tokens: u64,
    output_tokens: u64,
    text: String,
    reasoning: String,
    tool_calls: Vec<ToolCallPart>,
}

enum SingleTurnOutcome {
    Completed(SingleTurnCompleted),
    Cancelled,
    Steered,
    LoopDetected {
        detection: LoopDetection,
        clean_reasoning: String,
    },
}

struct WorkerExecContext {
    fork_id: String,
    worker_index: u32,
    label: String,
    scope_brief: String,
    kind: ForkKind,
    parent_continuation_id: String,
    initial_deltas: Vec<ConversationMessage>,
    allowed_tools: &'static [&'static str],
    strict_tools_active: bool,
    require_exact_prefix_first_turn: bool,
    supports_continue_final_message: bool,
    sampling: Option<SamplingConfig>,
    reasoning_effort: Option<String>,
    client: FlareClient,
    cancel_rx: watch::Receiver<bool>,
    steer: Option<SteerChannel>,
    steer_guard: Option<WorkerSteerGuard>,
    initial_steer_cursor: u64,
    worker_terminate_baseline: u64,
    event_tx: mpsc::UnboundedSender<AgentEvent>,
}

impl WorkerExecContext {
    fn is_worker_terminated(&self) -> bool {
        self.steer
            .as_ref()
            .is_some_and(|sc| sc.terminated_since(self.worker_terminate_baseline))
    }
}

struct WorkerFinished {
    ret: WorkerReturn,
    deleted_continuations: usize,
    executed_commands: Vec<StoredCommandRecord>,
}

enum WorkerRunOutcome {
    Finished(WorkerFinished),
    Cancelled {
        deleted_continuations: usize,
    },
    TerminatedByUser {
        deleted_continuations: usize,
        executed_commands: Vec<StoredCommandRecord>,
    },
    Failed {
        message: String,
        deleted_continuations: usize,
        executed_commands: Vec<StoredCommandRecord>,
    },
}

fn build_fork_activation_deltas(
    all_turn_calls: &[ToolCallPart],
    active_call_id: &str,
    active_assignment: &str,
    status_label: &str,
    user_directive: &str,
) -> Vec<ConversationMessage> {
    let total = all_turn_calls.len();
    let active_pos = all_turn_calls
        .iter()
        .position(|tc| tc.id == active_call_id)
        .map(|i| i + 1)
        .unwrap_or(1);
    let assignment_preview = clamp_summary(active_assignment, MAX_FORK_PROMPT_CHARS);

    let mut deltas: Vec<ConversationMessage> = all_turn_calls
        .iter()
        .enumerate()
        .map(|(idx, tc)| {
            let call_num = idx + 1;
            let content = if tc.id == active_call_id {
                if total > 1 {
                    format!(
                        "{status_label} — ACTIVE CALL {active_pos} OF {total}: {assignment_preview}"
                    )
                } else {
                    format!("{status_label} — ACTIVE TRANSACTION SCOPE: {assignment_preview}")
                }
            } else {
                format!(
                    "[PARALLEL SIBLING — call {call_num} of {total} is running independently in its own separate worker (no collision); ignore it here and focus only on your active assignment, call {active_pos} of {total} ({assignment_preview}).]"
                )
            };
            ConversationMessage {
                role: Role::Tool as i32,
                parts: vec![MessagePart {
                    part: Some(message_part::Part::ToolResult(ToolResultPart {
                        id: tc.id.clone(),
                        name: tc.name.clone(),
                        content,
                        is_error: false,
                        image_urls: Vec::new(),
                    })),
                }],
                phase: String::new(),
            }
        })
        .collect();
    deltas.push(text_message(Role::User, user_directive));
    deltas
}

const WORKER_REPEAT_WINDOW: usize = 12;
const MICRO_READ_LINE_THRESHOLD: usize = 12;
const MAX_MICRO_READS_PER_UNCHANGED_FILE: usize = 6;
const MAX_REDUNDANT_READ_STRIKES: usize = 4;
const MAX_READONLY_WRITE_STRIKES: usize = 2;
const MAX_EXPLORE_NOOP_SHELL_STRIKES: usize = 3;
const MAX_PREMATURE_FINISH_RETRIES: usize = 2;

#[derive(Default)]
struct WorkerProgressGuard {
    last_call_signature: Option<Vec<(String, String)>>,
    consecutive_identical_calls: usize,
    recent_call_sigs: VecDeque<Vec<(String, String)>>,
    read_spans: HashMap<String, Vec<(usize, usize)>>,
    full_file_reads: HashSet<String>,
    micro_reads_per_file: HashMap<String, usize>,
    redundant_read_strikes: usize,
    readonly_write_attempts: usize,
    consecutive_noop_shells: usize,
}

#[derive(Debug)]
enum RepeatVerdict {
    Allow,
    Nudge(String),
    Terminate(String),
}

impl WorkerProgressGuard {
    fn on_workspace_mutation(&mut self) {
        self.recent_call_sigs.clear();
        self.read_spans.clear();
        self.full_file_reads.clear();
        self.micro_reads_per_file.clear();
        self.redundant_read_strikes = 0;
    }

    fn check_round_signature(&mut self, sig: Vec<(String, String)>) -> RepeatVerdict {
        if self.last_call_signature.as_ref() == Some(&sig) {
            self.consecutive_identical_calls += 1;
        } else {
            self.last_call_signature = Some(sig.clone());
            self.consecutive_identical_calls = 0;
        }
        let prior_in_window = self
            .recent_call_sigs
            .iter()
            .filter(|prev| *prev == &sig)
            .count();
        self.recent_call_sigs.push_back(sig);
        while self.recent_call_sigs.len() > WORKER_REPEAT_WINDOW {
            self.recent_call_sigs.pop_front();
        }

        if self.consecutive_identical_calls >= 3 {
            return RepeatVerdict::Terminate(
                "worker repeated identical tool calls across 4 consecutive rounds without progress"
                    .into(),
            );
        }
        if prior_in_window >= 3 {
            return RepeatVerdict::Terminate(
                "worker cycled between identical tool calls across recent rounds without progress"
                    .into(),
            );
        }
        if self.consecutive_identical_calls == 2 || prior_in_window == 2 {
            return RepeatVerdict::Nudge(
                "Repeated identical tool call detected. Do NOT repeat the same call or cycle between the same arguments; take a different action or call `finish(success, summary, pins)` now.".into(),
            );
        }
        RepeatVerdict::Allow
    }

    /// Inspects a `read` tool call before execution to reject redundant re-reads of unchanged
    /// spans and runaway micro-read loops on the same file. Counts at most one strike per round so
    /// a parallel batch of verification reads never terminates a worker before it sees a nudge.
    fn check_read_before_exec(
        &mut self,
        arguments_json: &str,
        already_struck_this_round: bool,
    ) -> RepeatVerdict {
        let Ok(val) = serde_json::from_str::<serde_json::Value>(arguments_json) else {
            return RepeatVerdict::Allow;
        };
        let Some(raw_path) = val.get("path").and_then(|v| v.as_str()) else {
            return RepeatVerdict::Allow;
        };
        let path = normalize_guard_path(raw_path);
        if path.is_empty() {
            return RepeatVerdict::Allow;
        }
        let start = val
            .get("start_line")
            .and_then(|v| v.as_i64())
            .filter(|&n| n >= 1)
            .map(|n| n as usize);
        let end = val
            .get("end_line")
            .and_then(|v| v.as_i64())
            .filter(|&n| n >= 1)
            .map(|n| n as usize);

        let covered = if self.full_file_reads.contains(&path) {
            true
        } else if let (Some(s), Some(e)) = (start, end) {
            let hi = e.max(s);
            self.read_spans
                .get(&path)
                .is_some_and(|spans| spans.iter().any(|&(a, b)| a <= s && hi <= b))
        } else {
            false
        };

        if covered {
            if !already_struck_this_round {
                self.redundant_read_strikes += 1;
                if self.redundant_read_strikes >= MAX_REDUNDANT_READ_STRIKES {
                    return RepeatVerdict::Terminate(
                        "worker repeatedly re-read unchanged file ranges without progress".into(),
                    );
                }
            }
            return RepeatVerdict::Nudge(format!(
                "Redundant read: `{path}` lines {}-{} were already read earlier in this fork and the file has not changed. Use the numbered lines already in context or call `finish(success, summary, pins)` now.",
                start.unwrap_or(1),
                end.map(|e| e.to_string()).unwrap_or_else(|| "EOF".into()),
            ));
        }

        if let (Some(s), Some(e)) = (start, end)
            && e >= s
            && (e - s + 1) <= MICRO_READ_LINE_THRESHOLD
            && self.read_spans.contains_key(&path)
        {
            let count = self.micro_reads_per_file.entry(path.clone()).or_insert(0);
            *count += 1;
            if *count >= MAX_MICRO_READS_PER_UNCHANGED_FILE {
                if !already_struck_this_round {
                    self.redundant_read_strikes += 1;
                    if self.redundant_read_strikes >= MAX_REDUNDANT_READ_STRIKES {
                        return RepeatVerdict::Terminate(
                            "worker issued excessive tiny reads on an unchanged file without progress"
                                .into(),
                        );
                    }
                }
                return RepeatVerdict::Nudge(format!(
                    "Too many tiny line-by-line reads on unchanged `{path}`. Read a larger section in one call (up to 2,000 lines) or call `finish(success, summary, pins)` now."
                ));
            }
        }

        RepeatVerdict::Allow
    }

    fn reset_redundant_read_strikes(&mut self) {
        self.redundant_read_strikes = 0;
    }

    fn record_read_success(&mut self, arguments_json: &str, summary: &str, content: &str) {
        let Ok(val) = serde_json::from_str::<serde_json::Value>(arguments_json) else {
            return;
        };
        let Some(raw_path) = val.get("path").and_then(|v| v.as_str()) else {
            return;
        };
        let path = normalize_guard_path(raw_path);
        if path.is_empty() {
            return;
        }
        if !content.starts_with('[') {
            self.full_file_reads.insert(path.clone());
        }
        if let Some((start, end)) = parse_read_span_from_summary(summary) {
            let spans = self.read_spans.entry(path).or_default();
            spans.push((start, end));
            spans.sort_unstable();
            let mut merged: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
            for (s, e) in spans.drain(..) {
                if let Some((_, prev_e)) = merged.last_mut()
                    && s <= prev_e.saturating_add(1)
                {
                    *prev_e = (*prev_e).max(e);
                } else {
                    merged.push((s, e));
                }
            }
            *spans = merged;
        }
    }

    fn reset_noop_shells(&mut self) {
        self.consecutive_noop_shells = 0;
    }

    /// Blocks consecutive no-op shell probes inside read-only `scout` transactions (such as
    /// `echo ...` placeholders emitted when a model tries to call `modify`/`write` while
    /// constrained to `read`/`shell`/`finish`).
    fn check_scout_shell_before_exec(&mut self, arguments_json: &str) -> RepeatVerdict {
        if !is_scout_noop_shell_command(arguments_json) {
            self.consecutive_noop_shells = 0;
            return RepeatVerdict::Allow;
        }
        self.consecutive_noop_shells += 1;
        // After a read-only write error, escalate on the very first no-op probe instead of
        // waiting for a second one.
        let effective_strikes = self.consecutive_noop_shells
            + usize::from(self.readonly_write_attempts > 0);
        if effective_strikes >= MAX_EXPLORE_NOOP_SHELL_STRIKES {
            return RepeatVerdict::Terminate(
                "read-only scout transaction issued consecutive no-op shell commands without progress; call finish(success, summary, pins) to return to the main thread"
                    .into(),
            );
        }
        if effective_strikes >= 2 {
            return RepeatVerdict::Nudge(
                "No-op shell command blocked inside read-only scout. Callable tools here are ONLY `read`, `grep`, `shell`, and `finish` (`edit`, `write`, and `modify` are NOT callable until you call `finish`). Call `finish(success, summary, pins)` now to return to the main thread."
                    .into(),
            );
        }
        RepeatVerdict::Allow
    }

    /// Tracks attempts to modify the read-only source tree inside a `scout` transaction.
    fn on_scout_readonly_write_error(&mut self) -> RepeatVerdict {
        self.readonly_write_attempts += 1;
        if self.readonly_write_attempts >= MAX_READONLY_WRITE_STRIKES {
            return RepeatVerdict::Terminate(
                "read-only scout transaction repeatedly attempted to modify the source tree; call modify on the main thread for edits"
                    .into(),
            );
        }
        RepeatVerdict::Nudge(
            "\n\n[SCOUT — READ-ONLY WRITE BLOCKED] The source tree is mounted read-only, and `edit`, `write`, and `modify` are NOT callable inside `scout`. Call `finish(success: true, summary, pins)` NOW to return to the main thread, where `modify` is callable."
                .into(),
        )
    }
}

fn is_scout_noop_shell_command(arguments_json: &str) -> bool {
    let Ok(val) = serde_json::from_str::<serde_json::Value>(arguments_json) else {
        return false;
    };
    let Some(cmd) = val.get("command").and_then(|v| v.as_str()) else {
        return false;
    };
    let trimmed = cmd.trim();
    if trimmed.is_empty() || trimmed == "true" || trimmed == ":" {
        return true;
    }
    let has_shell_ops = trimmed.contains('\n')
        || trimmed.contains('|')
        || trimmed.contains('>')
        || trimmed.contains('<')
        || trimmed.contains(';')
        || trimmed.contains('&')
        || trimmed.contains("$(")
        || trimmed.contains('`');
    if has_shell_ops {
        return false;
    }
    let first = trimmed.split_whitespace().next().unwrap_or("");
    matches!(first, "echo" | "printf" | "true" | ":")
}

fn normalize_guard_path(raw: &str) -> String {
    let trimmed = raw.trim().replace('\\', "/");
    trimmed
        .strip_prefix("./")
        .unwrap_or(&trimmed)
        .to_owned()
}

fn parse_read_span_from_summary(summary: &str) -> Option<(usize, usize)> {
    // Summary format from `tools::ToolExecutor::read`: "<path>:<start>-<end> (<n> lines)".
    let head = summary.split_whitespace().next()?;
    let range = head.rsplit_once(':')?.1;
    let (s, e) = range.split_once('-')?;
    let start = s.parse::<usize>().ok()?;
    let end = e.parse::<usize>().ok()?;
    (start >= 1 && end >= start).then_some((start, end))
}

async fn run_single_worker(
    mut ctx: WorkerExecContext,
    mut executor: ToolExecutor,
    authorizer: ScreenedAuthorizer<'_>,
) -> WorkerRunOutcome {
    let mut active_worker_cont: Option<String> = None;
    let mut deleted_continuations: usize = 0;
    let mut current_cont_id = ctx.parent_continuation_id.clone();
    let mut current_cont_is_append = false;
    let mut delta_messages = std::mem::take(&mut ctx.initial_deltas);
    let mut continue_final_message = String::new();
    let mut is_first_round = true;
    let mut loop_breaks_used: usize = 0;
    let mut loop_break_base_len: Option<usize> = None;
    let mut empty_tool_retries: usize = 0;
    let mut premature_finish_retries: usize = 0;
    let mut workspace_tools_executed: usize = 0;
    let mut disallowed_tool_hits: usize = 0;
    let mut progress_guard = WorkerProgressGuard::default();
    let mut worker_steer_cursor = ctx.initial_steer_cursor;
    let mut executed_commands: Vec<StoredCommandRecord> = Vec::new();

    let final_return = loop {
        if *ctx.cancel_rx.borrow() {
            let deleted = delete_active_worker_continuation(
                &ctx.client,
                &ctx.parent_continuation_id,
                &mut active_worker_cont,
                &mut deleted_continuations,
            )
            .await;
            return WorkerRunOutcome::Cancelled {
                deleted_continuations: deleted,
            };
        }
        if ctx.is_worker_terminated() {
            let deleted = delete_active_worker_continuation(
                &ctx.client,
                &ctx.parent_continuation_id,
                &mut active_worker_cont,
                &mut deleted_continuations,
            )
            .await;
            return WorkerRunOutcome::TerminatedByUser {
                deleted_continuations: deleted,
                executed_commands,
            };
        }

        if let Some(ref guard) = ctx.steer_guard {
            let steers = guard.take_for_worker(&mut worker_steer_cursor);
            if !steers.is_empty() {
                for (steer_id, message) in &steers {
                    let _ = ctx.event_tx.send(AgentEvent::WorkerSteered {
                        fork_id: ctx.fork_id.clone(),
                        worker_index: ctx.worker_index,
                        steer_id: *steer_id,
                        message: message.clone(),
                    });
                }
                delta_messages.push(text_message(
                    Role::User,
                    &format_worker_steer_message(&steers),
                ));
            }
        }
        let round_tool_interrupt_baseline = ctx
            .steer
            .as_ref()
            .map_or(0, SteerChannel::tool_interrupt_seq);

        // Append continuations end at plain-text `</tool_result>` rather than a special EOS token;
        // when a mid-turn `User` steer or loop-break message is appended onto one, BPE can merge
        // `>` + `\n\n` across that 1-token boundary, so relax `require_exact_prefix` for that turn
        // while still reusing the full cached prefix up to the merge point.
        let require_exact_prefix = continue_final_message.is_empty()
            && loop_breaks_used == 0
            && empty_tool_retries == 0
            && (!current_cont_is_append || delta_messages.is_empty())
            && (!is_first_round || ctx.require_exact_prefix_first_turn);

        let turn_res = stream_worker_turn(
            &ctx.client,
            &current_cont_id,
            delta_messages.clone(),
            ctx.strict_tools_active
                .then(|| allowed_tool_choice(ctx.allowed_tools, true)),
            true,
            None,
            ctx.sampling,
            continue_final_message.clone(),
            require_exact_prefix,
            ctx.reasoning_effort.clone(),
            &ctx.cancel_rx,
            ctx.steer
                .as_ref()
                .map(|s| (s, worker_steer_cursor, ctx.worker_terminate_baseline)),
            WorkerThinkingTarget {
                event_tx: &ctx.event_tx,
                fork_id: &ctx.fork_id,
                worker_index: ctx.worker_index,
            },
        )
        .await;
        continue_final_message.clear();

        let done = match turn_res {
            Ok(WorkerTurnOutcome::Completed(done)) => {
                is_first_round = false;
                loop_break_base_len = None;
                done
            }
            Ok(WorkerTurnOutcome::Steered) => {
                if let Some(base_len) = loop_break_base_len.take() {
                    delta_messages.truncate(base_len);
                }
                continue;
            }
            Ok(WorkerTurnOutcome::Cancelled) => {
                let deleted = delete_active_worker_continuation(
                    &ctx.client,
                    &ctx.parent_continuation_id,
                    &mut active_worker_cont,
                    &mut deleted_continuations,
                )
                .await;
                return WorkerRunOutcome::Cancelled {
                    deleted_continuations: deleted,
                };
            }
            Ok(WorkerTurnOutcome::TerminatedByUser) => {
                let deleted = delete_active_worker_continuation(
                    &ctx.client,
                    &ctx.parent_continuation_id,
                    &mut active_worker_cont,
                    &mut deleted_continuations,
                )
                .await;
                return WorkerRunOutcome::TerminatedByUser {
                    deleted_continuations: deleted,
                    executed_commands,
                };
            }
            Ok(WorkerTurnOutcome::LoopDetected {
                reason,
                clean_reasoning,
            }) => {
                if loop_breaks_used < MAX_LOOP_BREAKS_PER_TURN {
                    loop_breaks_used += 1;
                    if let Some(base_len) = loop_break_base_len {
                        delta_messages.truncate(base_len);
                    } else {
                        loop_break_base_len = Some(delta_messages.len());
                    }
                    let kept = clean_reasoning.chars().count();
                    let use_continue =
                        ctx.supports_continue_final_message && kept >= MIN_KEPT_REASONING_CHARS;
                    let _ = ctx.event_tx.send(AgentEvent::LoopBroken {
                        reason,
                        kept_reasoning_chars: if use_continue { kept } else { 0 },
                    });
                    if use_continue {
                        delta_messages.push(ConversationMessage {
                            role: Role::Assistant as i32,
                            parts: vec![MessagePart {
                                part: Some(message_part::Part::Reasoning(clean_reasoning)),
                            }],
                            phase: String::new(),
                        });
                        continue_final_message = "content".to_owned();
                    } else {
                        delta_messages.push(text_message(
                            Role::User,
                            "You entered a repetition loop. Stop repeating and invoke the next workspace tool or call `finish(success, summary, pins)`.",
                        ));
                    }
                    continue;
                }
                break WorkerReturn {
                    success: false,
                    summary: "worker entered a repetition loop".into(),
                    pins: Vec::new(),
                    image_pins: Vec::new(),
                };
            }
            Err(err) => {
                let deleted = delete_active_worker_continuation(
                    &ctx.client,
                    &ctx.parent_continuation_id,
                    &mut active_worker_cont,
                    &mut deleted_continuations,
                )
                .await;
                return WorkerRunOutcome::Failed {
                    message: err.to_string(),
                    deleted_continuations: deleted,
                    executed_commands,
                };
            }
        };

        let _ = ctx.event_tx.send(AgentEvent::WorkerTurnCompleted {
            fork_id: ctx.fork_id.clone(),
            worker_index: ctx.worker_index,
            prompt_tokens: done.prompt_tokens,
            reused_tokens: done.reused_tokens,
            parent_prefix_tokens: done.parent_prefix_tokens,
            output_tokens: done.output_tokens,
        });

        // Eagerly delete the previous worker continuation as soon as the next round produces a
        // successor so each live worker occupies at most one entry in ContinuationStore.
        if !done.continuation_id.is_empty() {
            advance_worker_continuation(
                &ctx.client,
                &ctx.parent_continuation_id,
                &mut active_worker_cont,
                &done.continuation_id,
                &mut deleted_continuations,
            )
            .await;
            current_cont_id = done.continuation_id.clone();
            current_cont_is_append = false;
        }

        if done.tool_calls.is_empty() {
            if let Some(parsed) = parse_worker_return_json(&done.text) {
                break parsed;
            }
            if done.finish_reason == "length" {
                break WorkerReturn {
                    success: false,
                    summary: "worker reached output token limit before calling finish".into(),
                    pins: Vec::new(),
                    image_pins: Vec::new(),
                };
            }
            if empty_tool_retries < 1 {
                empty_tool_retries += 1;
                delta_messages = vec![text_message(
                    Role::User,
                    "Call a workspace tool to continue, or call `finish(success, summary, pins)` to return your result.",
                )];
                continue;
            }
            break WorkerReturn {
                success: false,
                summary: if done.text.trim().is_empty() {
                    "worker stopped without calling finish".to_owned()
                } else {
                    done.text.trim().to_owned()
                },
                pins: Vec::new(),
                image_pins: Vec::new(),
            };
        }

        // Handle `finish` cleanly: when called alone, parse `{success, summary, pins}` and exit
        // without an extra synthesis round trip.
        let workspace_calls: Vec<&ToolCallPart> = done
            .tool_calls
            .iter()
            .filter(|tc| tc.name != "finish")
            .collect();
        let finish_calls: Vec<&ToolCallPart> = done
            .tool_calls
            .iter()
            .filter(|tc| tc.name == "finish")
            .collect();

        if workspace_calls.is_empty() && !finish_calls.is_empty() {
            match parse_worker_return_json(&finish_calls[0].arguments_json) {
                Some(parsed) => {
                    // Do not let a freshly opened transaction bail out before executing a single
                    // workspace tool (for example, mistaking the fork activation delta for a
                    // dangling transaction). Reprompt quietly so the worker actually gathers facts
                    // or performs edits first.
                    let premature_close = workspace_tools_executed == 0
                        && (!parsed.success
                            || disallowed_tool_hits > 0
                            || matches!(ctx.kind, ForkKind::Modify)
                            || parsed.summary.trim().is_empty());
                    if premature_close && premature_finish_retries < MAX_PREMATURE_FINISH_RETRIES {
                        premature_finish_retries += 1;
                        let nudge = match ctx.kind {
                            ForkKind::Scout => format!(
                                "You are NOW INSIDE the freshly opened read-only scout workspace (not on the main thread). You have not called `read` or `shell` yet for: {}. Call `read` or `shell` now to gather actionable intelligence quickly, then call `finish(success: true, summary, pins)` with your synthesis.",
                                ctx.scope_brief
                            ),
                            ForkKind::Audit => format!(
                                "You are NOW INSIDE the freshly opened read-only audit workspace (not on the main thread). You have not called `read` or `shell` yet for: {}. Call `read` or `shell` now to inspect the target code against the stated invariants, then call `finish(success: true, summary, pins)` with your structured file:line findings.",
                                ctx.scope_brief
                            ),
                            ForkKind::Modify => format!(
                                "You are NOW INSIDE the freshly opened edit transaction (not on the main thread, and not in a dangling transaction). You have not called any workspace tools (`read`, `grep`, `shell`, `edit`, `write`) yet for: {}. Use workspace tools to perform the requested work now, then call `finish(success, summary, pins)` with your actual results.",
                                ctx.scope_brief
                            ),
                        };
                        delta_messages = finish_calls
                            .iter()
                            .map(|tc| ConversationMessage {
                                role: Role::Tool as i32,
                                parts: vec![MessagePart {
                                    part: Some(message_part::Part::ToolResult(ToolResultPart {
                                        id: tc.id.clone(),
                                        name: tc.name.clone(),
                                        content: nudge.clone(),
                                        is_error: true,
                                        image_urls: Vec::new(),
                                    })),
                                }],
                                phase: String::new(),
                            })
                            .collect();
                        continue;
                    }
                    // If an unread steer arrived right before a successful `finish`, give this
                    // worker one chance to incorporate it inside its open workspace/overlay before
                    // closing the transaction.
                    if parsed.success
                        && ctx
                            .steer
                            .as_ref()
                            .is_some_and(|sc| sc.has_unread(worker_steer_cursor))
                    {
                        delta_messages = finish_calls
                            .iter()
                            .map(|tc| ConversationMessage {
                                role: Role::Tool as i32,
                                parts: vec![MessagePart {
                                    part: Some(message_part::Part::ToolResult(ToolResultPart {
                                        id: tc.id.clone(),
                                        name: tc.name.clone(),
                                        content: "The user sent mid-transaction steering before this transaction closed. Review the user's message below, adjust your work if needed, and call `finish` again.".into(),
                                        is_error: true,
                                        image_urls: Vec::new(),
                                    })),
                                }],
                                phase: String::new(),
                            })
                            .collect();
                        continue;
                    }
                    break parsed;
                }
                None => {
                    delta_messages = finish_calls
                        .iter()
                        .map(|tc| ConversationMessage {
                            role: Role::Tool as i32,
                            parts: vec![MessagePart {
                                part: Some(message_part::Part::ToolResult(ToolResultPart {
                                    id: tc.id.clone(),
                                    name: tc.name.clone(),
                                    content: "invalid finish arguments; provide {\"success\": bool, \"summary\": string, \"pins\": [...]}".into(),
                                    is_error: true,
                                    image_urls: Vec::new(),
                                })),
                            }],
                            phase: String::new(),
                        })
                        .collect();
                    continue;
                }
            }
        }

        // Detect consecutive or short-cycle identical worker tool-call loops without capping
        // distinct progress.
        let call_sig: Vec<(String, String)> = done
            .tool_calls
            .iter()
            .map(|tc| (tc.name.clone(), tc.arguments_json.clone()))
            .collect();
        match progress_guard.check_round_signature(call_sig) {
            RepeatVerdict::Terminate(reason) => {
                break WorkerReturn {
                    success: false,
                    summary: reason,
                    pins: Vec::new(),
                    image_pins: Vec::new(),
                };
            }
            RepeatVerdict::Nudge(msg) => {
                delta_messages = done
                    .tool_calls
                    .iter()
                    .map(|tc| ConversationMessage {
                        role: Role::Tool as i32,
                        parts: vec![MessagePart {
                            part: Some(message_part::Part::ToolResult(ToolResultPart {
                                id: tc.id.clone(),
                                name: tc.name.clone(),
                                content: msg.clone(),
                                is_error: true,
                                image_urls: Vec::new(),
                            })),
                        }],
                        phase: String::new(),
                    })
                    .collect();
                continue;
            }
            RepeatVerdict::Allow => {}
        }

        let single_shell = done.tool_calls.len() == 1 && done.tool_calls[0].name == "shell";
        let mut next_deltas: Vec<ConversationMessage> = Vec::with_capacity(done.tool_calls.len());
        let mut terminate_reason: Option<String> = None;
        let mut round_had_redundant_read = false;
        let mut round_had_fresh_progress = false;

        for (call_idx, tc) in done.tool_calls.iter().enumerate() {
            if *ctx.cancel_rx.borrow() {
                let deleted = delete_active_worker_continuation(
                    &ctx.client,
                    &ctx.parent_continuation_id,
                    &mut active_worker_cont,
                    &mut deleted_continuations,
                )
                .await;
                return WorkerRunOutcome::Cancelled {
                    deleted_continuations: deleted,
                };
            }
            if ctx.is_worker_terminated() {
                let deleted = delete_active_worker_continuation(
                    &ctx.client,
                    &ctx.parent_continuation_id,
                    &mut active_worker_cont,
                    &mut deleted_continuations,
                )
                .await;
                return WorkerRunOutcome::TerminatedByUser {
                    deleted_continuations: deleted,
                    executed_commands,
                };
            }

            // After the first tool call completes, skip remaining unstarted calls in the same
            // batch if the user sent mid-transaction steering so the worker sees it right away.
            if call_idx > 0
                && ctx
                    .steer
                    .as_ref()
                    .is_some_and(|sc| sc.has_unread(worker_steer_cursor))
            {
                let skip_msg =
                    "Skipped because the user sent mid-transaction steering guidance.".to_owned();
                next_deltas.push(ConversationMessage {
                    role: Role::Tool as i32,
                    parts: vec![MessagePart {
                        part: Some(message_part::Part::ToolResult(ToolResultPart {
                            id: tc.id.clone(),
                            name: tc.name.clone(),
                            content: skip_msg,
                            is_error: true,
                            image_urls: Vec::new(),
                        })),
                    }],
                    phase: String::new(),
                });
                continue;
            }

            if tc.name == "finish" {
                next_deltas.push(ConversationMessage {
                    role: Role::Tool as i32,
                    parts: vec![MessagePart {
                        part: Some(message_part::Part::ToolResult(ToolResultPart {
                            id: tc.id.clone(),
                            name: tc.name.clone(),
                            content: "Call `finish` alone after inspecting the other tool results."
                                .into(),
                            is_error: true,
                            image_urls: Vec::new(),
                        })),
                    }],
                    phase: String::new(),
                });
                continue;
            }

            if !ctx.allowed_tools.contains(&tc.name.as_str()) {
                disallowed_tool_hits += 1;
                let msg = match tc.name.as_str() {
                    "scout" | "audit" | "modify" if workspace_tools_executed == 0 => {
                        match ctx.kind {
                            ForkKind::Scout => format!(
                                "Tool `{}` is only callable on the main thread — you are ALREADY inside the freshly opened read-only `scout` workspace for: {}. Use `read` or `shell` now to gather the requested intelligence, then call `finish(success: true, summary, pins)`.",
                                tc.name, ctx.scope_brief
                            ),
                            ForkKind::Audit => format!(
                                "Tool `{}` is only callable on the main thread — you are ALREADY inside the freshly opened read-only `audit` workspace for: {}. Use `read`, `grep`, or `shell` now to audit the target code against the stated invariants, then call `finish(success: true, summary, pins)`.",
                                tc.name, ctx.scope_brief
                            ),
                            ForkKind::Modify => format!(
                                "Tool `{}` is only callable on the main thread — you are ALREADY inside the freshly opened edit workspace for: {}. Use `read`, `grep`, `edit`, `write`, or `shell` now to perform the requested work, then call `finish(success, summary, pins)`.",
                                tc.name, ctx.scope_brief
                            ),
                        }
                    }
                    "scout" | "audit" | "modify" => format!(
                        "Tool `{}` is NOT available inside an active workspace (only callable on the main thread). Continue with your workspace tools ({}) or call `finish(success, summary, pins)` alone once your mission is complete.",
                        tc.name,
                        ctx.allowed_tools.join(", ")
                    ),
                    "edit" | "write" if ctx.kind.is_read_only() => format!(
                        "Tool `{}` is not callable inside a read-only `{}` transaction (callable tools here: `read`, `grep`, `shell`, `finish`). Call `finish(success, summary, pins)` alone to return to the main thread, where `modify` is callable.",
                        tc.name,
                        if ctx.kind == ForkKind::Audit { "audit" } else { "scout" }
                    ),
                    other => format!(
                        "Tool `{other}` is not callable in this transaction (callable tools: {}).",
                        ctx.allowed_tools.join(", ")
                    ),
                };
                next_deltas.push(ConversationMessage {
                    role: Role::Tool as i32,
                    parts: vec![MessagePart {
                        part: Some(message_part::Part::ToolResult(ToolResultPart {
                            id: tc.id.clone(),
                            name: tc.name.clone(),
                            content: msg,
                            is_error: true,
                            image_urls: Vec::new(),
                        })),
                    }],
                    phase: String::new(),
                });
                continue;
            }

            if tc.name == "read" {
                match progress_guard
                    .check_read_before_exec(&tc.arguments_json, round_had_redundant_read)
                {
                    RepeatVerdict::Terminate(reason) => {
                        terminate_reason = Some(reason);
                        break;
                    }
                    RepeatVerdict::Nudge(msg) => {
                        round_had_redundant_read = true;
                        let _ = ctx.event_tx.send(AgentEvent::WorkerToolCall {
                            fork_id: ctx.fork_id.clone(),
                            worker_index: ctx.worker_index,
                            label: ctx.label.clone(),
                            call_id: tc.id.clone(),
                            name: tc.name.clone(),
                            arguments_json: tc.arguments_json.clone(),
                        });
                        let card = ToolCard {
                            call_id: tc.id.clone(),
                            name: tc.name.clone(),
                            arguments_json: tc.arguments_json.clone(),
                            summary: "Redundant read blocked".into(),
                            content: msg.clone(),
                            is_error: true,
                            diff: None,
                            spill_log_path: None,
                            elapsed_ms: 0,
                        };
                        let _ = ctx.event_tx.send(AgentEvent::WorkerToolResult {
                            fork_id: ctx.fork_id.clone(),
                            worker_index: ctx.worker_index,
                            label: ctx.label.clone(),
                            card,
                        });
                        next_deltas.push(ConversationMessage {
                            role: Role::Tool as i32,
                            parts: vec![MessagePart {
                                part: Some(message_part::Part::ToolResult(ToolResultPart {
                                    id: tc.id.clone(),
                                    name: tc.name.clone(),
                                    content: msg,
                                    is_error: true,
                                    image_urls: Vec::new(),
                                })),
                            }],
                            phase: String::new(),
                        });
                        continue;
                    }
                    RepeatVerdict::Allow => {
                        progress_guard.reset_noop_shells();
                    }
                }
            } else if tc.name == "grep" {
                progress_guard.reset_noop_shells();
            }

            if ctx.kind.is_read_only() && tc.name == "shell" {
                match progress_guard.check_scout_shell_before_exec(&tc.arguments_json) {
                    RepeatVerdict::Terminate(reason) => {
                        terminate_reason = Some(reason);
                        break;
                    }
                    RepeatVerdict::Nudge(msg) => {
                        let _ = ctx.event_tx.send(AgentEvent::WorkerToolCall {
                            fork_id: ctx.fork_id.clone(),
                            worker_index: ctx.worker_index,
                            label: ctx.label.clone(),
                            call_id: tc.id.clone(),
                            name: tc.name.clone(),
                            arguments_json: tc.arguments_json.clone(),
                        });
                        let card = ToolCard {
                            call_id: tc.id.clone(),
                            name: tc.name.clone(),
                            arguments_json: tc.arguments_json.clone(),
                            summary: "No-op shell probe blocked".into(),
                            content: msg.clone(),
                            is_error: true,
                            diff: None,
                            spill_log_path: None,
                            elapsed_ms: 0,
                        };
                        let _ = ctx.event_tx.send(AgentEvent::WorkerToolResult {
                            fork_id: ctx.fork_id.clone(),
                            worker_index: ctx.worker_index,
                            label: ctx.label.clone(),
                            card,
                        });
                        next_deltas.push(ConversationMessage {
                            role: Role::Tool as i32,
                            parts: vec![MessagePart {
                                part: Some(message_part::Part::ToolResult(ToolResultPart {
                                    id: tc.id.clone(),
                                    name: tc.name.clone(),
                                    content: msg,
                                    is_error: true,
                                    image_urls: Vec::new(),
                                })),
                            }],
                            phase: String::new(),
                        });
                        continue;
                    }
                    RepeatVerdict::Allow => {}
                }
            }

            let _ = ctx.event_tx.send(AgentEvent::WorkerToolCall {
                fork_id: ctx.fork_id.clone(),
                worker_index: ctx.worker_index,
                label: ctx.label.clone(),
                call_id: tc.id.clone(),
                name: tc.name.clone(),
                arguments_json: tc.arguments_json.clone(),
            });

            let (display_tx, mut display_rx) = mpsc::unbounded_channel::<String>();
            let display_event_tx = ctx.event_tx.clone();
            let display_fork_id = ctx.fork_id.clone();
            let display_worker_idx = ctx.worker_index;
            let display_call_id = tc.id.clone();
            let display_pump = tokio::spawn(async move {
                while let Some(chunk) = display_rx.recv().await {
                    let _ = display_event_tx.send(AgentEvent::WorkerShellOutput {
                        fork_id: display_fork_id.clone(),
                        worker_index: display_worker_idx,
                        call_id: display_call_id.clone(),
                        chunk,
                    });
                }
            });

            let (append_tx, append_handle) = if single_shell {
                let (atx, mut arx) = mpsc::channel::<AppendChunk>(32);
                let client = ctx.client.clone();
                let parent_id = current_cont_id.clone();
                let tool_call_id = tc.id.clone();
                let scout_append_trailer = ctx.kind.is_read_only().then(|| {
                    let role = if ctx.kind == ForkKind::Audit { "audit" } else { "scout" };
                    format!(
                        "\n\n[{role} — read-only (`read`, `grep`, `shell`, `finish`) — mission: {}. Stay on-mission and return your findings via `finish(success, summary, pins)` once the requested review/information is gathered.]",
                        ctx.scope_brief
                    )
                });
                let handle = tokio::spawn(async move {
                    let (req_tx, req_rx) = mpsc::channel::<AppendRequest>(32);
                    let header = AppendHeader {
                        parent_continuation_id: parent_id,
                        role: Role::Tool as i32,
                        tool_call_id,
                        tool_name: "shell".into(),
                        is_error: false,
                        tools: Vec::new(),
                        core_parameters: BTreeMap::new().into_iter().collect(),
                        cache_salt: String::new(),
                        ephemeral_prefix_cache: true,
                    };
                    let _ = req_tx
                        .send(AppendRequest {
                            payload: Some(append_request::Payload::Header(header)),
                        })
                        .await;
                    let rpc = tokio::spawn(async move {
                        client.append(ReceiverStream::new(req_rx)).await
                    });
                    while let Some(chunk) = arx.recv().await {
                        if req_tx
                            .send(AppendRequest {
                                payload: Some(append_request::Payload::Chunk(chunk)),
                            })
                            .await
                            .is_err()
                        {
                            break;
                        }
                    }
                    if let Some(trailer) = scout_append_trailer {
                        let _ = req_tx
                            .send(AppendRequest {
                                payload: Some(append_request::Payload::Chunk(AppendChunk {
                                    text: trailer,
                                    flush_prefill: true,
                                })),
                            })
                            .await;
                    }
                    drop(req_tx);
                    rpc.await.ok().and_then(Result::ok)
                });
                (Some(atx), Some(handle))
            } else {
                (None, None)
            };

            let hooks = ShellStreamHooks {
                append_tx,
                display_tx: Some(display_tx),
                cancel: Some(ctx.cancel_rx.clone()),
                tool_interrupt: ctx.steer.as_ref().map(|sc| ToolInterruptHook {
                    rx: sc.subscribe_tool_interrupt(),
                    baseline_seq: round_tool_interrupt_baseline,
                    worker_steer_cursor,
                }),
                worker_terminate: ctx
                    .steer
                    .as_ref()
                    .map(|sc| (sc.subscribe_worker_terminate(), ctx.worker_terminate_baseline)),
            };

            workspace_tools_executed += 1;
            let outcome = if ctx.kind.is_read_only() {
                executor
                    .execute_readonly_json(&tc.id, &tc.name, &tc.arguments_json, &authorizer, hooks)
                    .await
            } else {
                executor
                    .execute_json(&tc.id, &tc.name, &tc.arguments_json, &authorizer, hooks)
                    .await
            };
            let _ = display_pump.await;

            if !outcome.is_error {
                round_had_fresh_progress = true;
                match tc.name.as_str() {
                    "read" => progress_guard.record_read_success(
                        &tc.arguments_json,
                        &outcome.summary,
                        &outcome.content,
                    ),
                    "edit" | "write" => progress_guard.on_workspace_mutation(),
                    "shell" if !ctx.kind.is_read_only() => {
                        progress_guard.on_workspace_mutation()
                    }
                    _ => {}
                }
            }

            let hit_readonly_fs = ctx.kind.is_read_only()
                && tc.name == "shell"
                && outcome
                    .content
                    .to_ascii_lowercase()
                    .contains("read-only file system");
            let readonly_verdict = if hit_readonly_fs {
                Some(progress_guard.on_scout_readonly_write_error())
            } else {
                None
            };

            let mut model_content = outcome.content.clone();
            let mut model_is_error = outcome.is_error;
            if let Some(RepeatVerdict::Nudge(ref notice)) = readonly_verdict {
                model_content.push_str(notice);
                model_is_error = true;
            }
            if tc.name == "shell" {
                let cmd = extract_json_raw_string_field(&tc.arguments_json, "command")
                    .unwrap_or_else(|| "shell".into());
                let status = match outcome.shell_disposition {
                    Some(ShellExecutionDisposition::Denied) => {
                        let reason = first_meaningful_line(&model_content)
                            .map(|l| sanitize_ledger_line(l, 80))
                            .unwrap_or_else(|| "authorization denied".into());
                        format!("denied (not run): {reason}")
                    }
                    Some(ShellExecutionDisposition::Skipped) => {
                        let reason = first_meaningful_line(&model_content)
                            .map(|l| sanitize_ledger_line(l, 80))
                            .unwrap_or_else(|| "rejected before launch".into());
                        format!("skipped (not run): {reason}")
                    }
                    Some(ShellExecutionDisposition::Executed) | None => {
                        summarize_command_outcome(&model_content, model_is_error)
                    }
                };
                record_worker_command(&mut executed_commands, cmd, status);
            }

            let card = ToolCard {
                call_id: tc.id.clone(),
                name: tc.name.clone(),
                arguments_json: tc.arguments_json.clone(),
                summary: outcome.summary,
                content: model_content.clone(),
                is_error: model_is_error,
                diff: outcome.diff,
                spill_log_path: outcome.spill_log_path,
                elapsed_ms: outcome.elapsed_ms,
            };
            let _ = ctx.event_tx.send(AgentEvent::WorkerToolResult {
                fork_id: ctx.fork_id.clone(),
                worker_index: ctx.worker_index,
                label: ctx.label.clone(),
                card: card.clone(),
            });

            let mut used_appended = false;
            if let Some(handle) = append_handle
                && let Ok(Some(resp)) = handle.await
                && let Some(info) = resp.continuation
            {
                let has_pending_steer = ctx
                    .steer
                    .as_ref()
                    .is_some_and(|sc| sc.has_unread(worker_steer_cursor));
                if !model_is_error && readonly_verdict.is_none() && !has_pending_steer {
                    advance_worker_continuation(
                        &ctx.client,
                        &ctx.parent_continuation_id,
                        &mut active_worker_cont,
                        &info.continuation_id,
                        &mut deleted_continuations,
                    )
                    .await;
                    current_cont_id = info.continuation_id;
                    current_cont_is_append = true;
                    used_appended = true;
                } else if ctx
                    .client
                    .delete_continuation_evicting(info.continuation_id, current_cont_id.clone())
                    .await
                    .is_ok()
                {
                    deleted_continuations += 1;
                }
            }

            if *ctx.cancel_rx.borrow() {
                let deleted = delete_active_worker_continuation(
                    &ctx.client,
                    &ctx.parent_continuation_id,
                    &mut active_worker_cont,
                    &mut deleted_continuations,
                )
                .await;
                return WorkerRunOutcome::Cancelled {
                    deleted_continuations: deleted,
                };
            }
            if ctx.is_worker_terminated() {
                let deleted = delete_active_worker_continuation(
                    &ctx.client,
                    &ctx.parent_continuation_id,
                    &mut active_worker_cont,
                    &mut deleted_continuations,
                )
                .await;
                return WorkerRunOutcome::TerminatedByUser {
                    deleted_continuations: deleted,
                    executed_commands,
                };
            }

            if let Some(RepeatVerdict::Terminate(reason)) = readonly_verdict {
                terminate_reason = Some(reason);
                break;
            }

            if !used_appended {
                let mut delta_content = model_content;
                if ctx.kind.is_read_only() {
                    let role = if ctx.kind == ForkKind::Audit { "audit" } else { "scout" };
                    let tools_list = ctx.allowed_tools.join("`, `");
                    let finish_sig = if ctx.allowed_tools.contains(&"view_image") {
                        "finish(success, summary, pins, image_pins)"
                    } else {
                        "finish(success, summary, pins)"
                    };
                    delta_content.push_str(&format!(
                        "\n\n[{role} — read-only (`{tools_list}`) — mission: {}. Stay on-mission and return your findings via `{finish_sig}` once the requested review/information is gathered.]",
                        ctx.scope_brief
                    ));
                }
                next_deltas.push(ConversationMessage {
                    role: Role::Tool as i32,
                    parts: vec![MessagePart {
                        part: Some(message_part::Part::ToolResult(ToolResultPart {
                            id: card.call_id,
                            name: card.name,
                            content: delta_content,
                            is_error: card.is_error,
                            image_urls: outcome.image_urls,
                        })),
                    }],
                    phase: String::new(),
                });
            }
        }

        if let Some(reason) = terminate_reason {
            break WorkerReturn {
                success: false,
                summary: reason,
                pins: Vec::new(),
                image_pins: Vec::new(),
            };
        }

        if !round_had_redundant_read && round_had_fresh_progress {
            progress_guard.reset_redundant_read_strikes();
        }

        delta_messages = next_deltas;
    };

    let deleted = delete_active_worker_continuation(
        &ctx.client,
        &ctx.parent_continuation_id,
        &mut active_worker_cont,
        &mut deleted_continuations,
    )
    .await;
    WorkerRunOutcome::Finished(WorkerFinished {
        ret: final_return,
        deleted_continuations: deleted,
        executed_commands,
    })
}

/// Where one worker's [`AgentEvent::WorkerThinking`] transitions are sent, and the worker identity
/// the records carry.
#[derive(Clone, Copy)]
struct WorkerThinkingTarget<'a> {
    event_tx: &'a mpsc::UnboundedSender<AgentEvent>,
    fork_id: &'a str,
    worker_index: u32,
}

/// Characters of a worker's reasoning an [`AgentEvent::WorkerReasoning`] record carries. The TUI
/// shows the newest few wrapped rows of that tail, so its length is independent of the phase's.
const WORKER_REASONING_TAIL_CHARS: usize = 512;

/// Minimum interval between two [`AgentEvent::WorkerReasoning`] records of one worker, so reasoning
/// deltas of one phase reach the TUI within this lag without one record per delta.
const WORKER_REASONING_FLUSH_INTERVAL: Duration = Duration::from_millis(100);

/// Returns at most `max_chars` trailing characters of `text`.
fn tail_chars(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    match text.char_indices().rev().nth(max_chars - 1) {
        Some((idx, _)) => text[idx..].to_owned(),
        None => text.to_owned(),
    }
}

/// Tracks whether a worker's model round sits in its reasoning phase and emits one
/// [`AgentEvent::WorkerThinking`] per transition plus throttled [`AgentEvent::WorkerReasoning`]
/// snapshots of the reasoning tail. The guard clears an active phase when dropped, so every exit
/// from the round — completion, cancellation, steering, loop break, or error — leaves the worker's
/// thinking indicator off.
struct WorkerThinkingGuard<'a> {
    target: WorkerThinkingTarget<'a>,
    active: bool,
    reasoning_flushed_at: Option<Instant>,
}

impl WorkerThinkingGuard<'_> {
    fn set(&mut self, active: bool) {
        if self.active == active {
            return;
        }
        self.active = active;
        self.reasoning_flushed_at = None;
        let _ = self.target.event_tx.send(AgentEvent::WorkerThinking {
            fork_id: self.target.fork_id.to_owned(),
            worker_index: self.target.worker_index,
            active,
        });
    }

    /// Reports the reasoning text the current worker round has accumulated, emitting one bounded
    /// tail snapshot when `WORKER_REASONING_FLUSH_INTERVAL` has elapsed since the previous one. A
    /// consumer replaces the tail each record carries, so a snapshot is the newest text of the
    /// phase, not a per-phase transcript.
    fn observe_reasoning(&mut self, reasoning: &str) {
        if self
            .reasoning_flushed_at
            .is_some_and(|at| at.elapsed() < WORKER_REASONING_FLUSH_INTERVAL)
        {
            return;
        }
        self.reasoning_flushed_at = Some(Instant::now());
        let _ = self.target.event_tx.send(AgentEvent::WorkerReasoning {
            fork_id: self.target.fork_id.to_owned(),
            worker_index: self.target.worker_index,
            tail: tail_chars(reasoning, WORKER_REASONING_TAIL_CHARS),
        });
    }
}

impl Drop for WorkerThinkingGuard<'_> {
    fn drop(&mut self) {
        self.set(false);
    }
}

enum WorkerTurnOutcome {
    Completed(SingleTurnCompleted),
    Cancelled,
    TerminatedByUser,
    Steered,
    LoopDetected {
        reason: String,
        clean_reasoning: String,
    },
}

#[allow(clippy::too_many_arguments)]
async fn stream_worker_turn(
    client: &FlareClient,
    parent_continuation_id: &str,
    delta_messages: Vec<ConversationMessage>,
    tool_choice: Option<ToolChoice>,
    parallel_tool_calls: bool,
    answer_constraint: Option<AnswerConstraint>,
    sampling: Option<SamplingConfig>,
    continue_final_message: String,
    require_exact_prefix: bool,
    reasoning_effort: Option<String>,
    cancel_rx: &watch::Receiver<bool>,
    steer: Option<(&SteerChannel, u64, u64)>,
    thinking_target: WorkerThinkingTarget<'_>,
) -> Result<WorkerTurnOutcome, HarnessError> {
    let (tx, rx) = mpsc::channel::<SessionClientEvent>(8);
    let mut thinking = WorkerThinkingGuard {
        target: thinking_target,
        active: false,
        reasoning_flushed_at: None,
    };
    let start = StartTurn {
        parent_continuation_id: parent_continuation_id.to_owned(),
        delta_messages,
        tools: Vec::new(),
        tool_choice,
        parallel_tool_calls,
        answer_constraint,
        sampling,
        core_parameters: BTreeMap::new().into_iter().collect(),
        cache_salt: String::new(),
        continue_final_message,
        max_output_tokens: None,
        thinking_token_budget: None,
        require_exact_prefix,
        reasoning_effort,
        ephemeral_prefix_cache: true,
    };
    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(start)),
    })
    .await
    .map_err(|_| HarnessError::StreamClosedEarly)?;
    let mut server_stream = client.session(ReceiverStream::new(rx)).await?;

    let mut cancel_watch = cancel_rx.clone();
    let mut loop_guard = LoopGuard::new();
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut parent_prefix_tokens: u64 = 0;
    let mut pending_calls: BTreeMap<u32, PendingToolCall> = BTreeMap::new();
    let mut completed_calls: Vec<(u32, ToolCallPart)> = Vec::new();

    loop {
        let next_msg = tokio::select! {
            biased;
            _ = async {
                while !*cancel_watch.borrow() {
                    if cancel_watch.changed().await.is_err() {
                        std::future::pending::<()>().await;
                    }
                }
            } => {
                let _ = tx.send(SessionClientEvent {
                    event: Some(session_client_event::Event::Cancel(CancelTurn {})),
                }).await;
                drop(tx);
                let _ = tokio::time::timeout(
                    std::time::Duration::from_millis(50),
                    server_stream.message(),
                ).await;
                return Ok(WorkerTurnOutcome::Cancelled);
            }
            _ = async {
                match steer {
                    Some((sc, _, terminate_baseline)) => {
                        sc.wait_for_worker_terminate(terminate_baseline).await
                    }
                    None => std::future::pending::<()>().await,
                }
            } => {
                let _ = tx.send(SessionClientEvent {
                    event: Some(session_client_event::Event::Cancel(CancelTurn {})),
                }).await;
                drop(tx);
                let _ = tokio::time::timeout(
                    std::time::Duration::from_millis(50),
                    server_stream.message(),
                ).await;
                return Ok(WorkerTurnOutcome::TerminatedByUser);
            }
            _ = async {
                match steer {
                    Some((sc, cursor, _)) => sc.wait_for_steer(cursor).await,
                    None => std::future::pending::<()>().await,
                }
            } => {
                let _ = tx.send(SessionClientEvent {
                    event: Some(session_client_event::Event::Cancel(CancelTurn {})),
                }).await;
                drop(tx);
                let _ = tokio::time::timeout(
                    std::time::Duration::from_millis(50),
                    server_stream.message(),
                ).await;
                return Ok(WorkerTurnOutcome::Steered);
            }
            msg = server_stream.message() => msg.map_err(ClientError::Grpc)?,
        };

        let Some(msg) = next_msg else {
            return Err(HarnessError::StreamClosedEarly);
        };
        let Some(ev) = msg.event else {
            continue;
        };
        match ev {
            session_server_event::Event::Started(s) => {
                parent_prefix_tokens = s.parent_prefix_tokens;
            }
            session_server_event::Event::ReasoningDelta(r) => {
                reasoning.push_str(&r.text);
                thinking.set(true);
                thinking.observe_reasoning(&reasoning);
                if let Some(detection) = loop_guard.push_reasoning(&r.text) {
                    let _ = tx
                        .send(SessionClientEvent {
                            event: Some(session_client_event::Event::Cancel(CancelTurn {})),
                        })
                        .await;
                    return Ok(WorkerTurnOutcome::LoopDetected {
                        reason: detection.reason,
                        clean_reasoning: detection.pre_loop_prefix,
                    });
                }
            }
            session_server_event::Event::TextDelta(t) => {
                text.push_str(&t.text);
                thinking.set(false);
                if let Some(detection) = loop_guard.push_text(&t.text) {
                    let _ = tx
                        .send(SessionClientEvent {
                            event: Some(session_client_event::Event::Cancel(CancelTurn {})),
                        })
                        .await;
                    let clean_reasoning = loop_guard.reasoning().to_owned();
                    return Ok(WorkerTurnOutcome::LoopDetected {
                        reason: detection.reason,
                        clean_reasoning,
                    });
                }
            }
            session_server_event::Event::ToolCallDelta(tc) => {
                thinking.set(false);
                let entry = pending_calls.entry(tc.call_index).or_default();
                if !tc.id.is_empty() {
                    entry.id = tc.id.clone();
                }
                if !tc.name.is_empty() {
                    entry.name = tc.name.clone();
                }
                if !tc.arguments_delta.is_empty() {
                    entry.arguments.push_str(&tc.arguments_delta);
                    if let Some(detection) = loop_guard.push_tool_args(
                        tc.call_index,
                        &entry.name,
                        &tc.arguments_delta,
                    ) {
                        let _ = tx
                            .send(SessionClientEvent {
                                event: Some(session_client_event::Event::Cancel(CancelTurn {})),
                            })
                            .await;
                        let clean_reasoning = loop_guard.reasoning().to_owned();
                        return Ok(WorkerTurnOutcome::LoopDetected {
                            reason: detection.reason,
                            clean_reasoning,
                        });
                    }
                }
                if tc.completed {
                    let args = if !tc.arguments_json.is_empty() {
                        tc.arguments_json.clone()
                    } else {
                        entry.arguments.clone()
                    };
                    let id = if !entry.id.is_empty() {
                        entry.id.clone()
                    } else {
                        format!("call-{}", tc.call_index)
                    };
                    completed_calls.push((
                        tc.call_index,
                        ToolCallPart {
                            id,
                            name: entry.name.clone(),
                            arguments_json: args,
                        },
                    ));
                }
            }
            session_server_event::Event::Completed(done) => {
                let cont_id = done
                    .continuation
                    .as_ref()
                    .map(|c| c.continuation_id.clone())
                    .unwrap_or_default();
                completed_calls.sort_by_key(|(idx, _)| *idx);
                return Ok(WorkerTurnOutcome::Completed(SingleTurnCompleted {
                    continuation_id: cont_id,
                    finish_reason: done.finish_reason,
                    prompt_tokens: done.prompt_tokens,
                    reused_tokens: done.reused_tokens,
                    parent_prefix_tokens,
                    output_tokens: done.output_tokens,
                    text,
                    reasoning,
                    tool_calls: completed_calls.into_iter().map(|(_, tc)| tc).collect(),
                }));
            }
            session_server_event::Event::Error(err) => {
                return Err(HarnessError::Session {
                    code: err.code,
                    message: err.message,
                });
            }
        }
    }
}

async fn advance_worker_continuation(
    client: &FlareClient,
    parent_id: &str,
    active_worker_cont: &mut Option<String>,
    new_id: &str,
    deleted_count: &mut usize,
) {
    if new_id.is_empty() || active_worker_cont.as_deref() == Some(new_id) {
        return;
    }
    if let Some(old) = active_worker_cont.take()
        && old != parent_id
        && client
            .delete_continuation_evicting(old, new_id.to_owned())
            .await
            .is_ok()
    {
        *deleted_count += 1;
    }
    if new_id != parent_id {
        *active_worker_cont = Some(new_id.to_owned());
    }
}

async fn delete_active_worker_continuation(
    client: &FlareClient,
    parent_id: &str,
    active_worker_cont: &mut Option<String>,
    deleted_count: &mut usize,
) -> usize {
    if let Some(old) = active_worker_cont.take()
        && old != parent_id
        && client
            .delete_continuation_evicting(old, parent_id.to_owned())
            .await
            .is_ok()
    {
        *deleted_count += 1;
    }
    *deleted_count
}

fn text_message(role: Role, text: &str) -> ConversationMessage {
    ConversationMessage {
        role: role as i32,
        parts: vec![MessagePart {
            part: Some(message_part::Part::Text(text.to_owned())),
        }],
        phase: String::new(),
    }
}

fn error_tool_card(tc: &ToolCallPart, summary: impl Into<String>, message: String) -> ToolCard {
    ToolCard {
        call_id: tc.id.clone(),
        name: tc.name.clone(),
        arguments_json: tc.arguments_json.clone(),
        summary: summary.into(),
        content: message,
        is_error: true,
        diff: None,
        spill_log_path: None,
        elapsed_ms: 0,
    }
}

fn clamp_summary(s: &str, max_chars: usize) -> String {
    let first_line = s.lines().next().unwrap_or("").trim();
    let mut chars = first_line.chars();
    let collected: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{collected}…")
    } else {
        collected
    }
}

fn stored_to_proto_message(msg: &StoredMessage) -> ConversationMessage {
    let role = match msg.role.as_str() {
        "system" => Role::System,
        "developer" => Role::Developer,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        _ => Role::User,
    };
    let mut parts = Vec::new();
    if role == Role::Tool {
        parts.push(MessagePart {
            part: Some(message_part::Part::ToolResult(ToolResultPart {
                id: msg.tool_call_id.clone().unwrap_or_default(),
                name: msg.tool_name.clone().unwrap_or_default(),
                content: msg.text.clone(),
                is_error: msg.is_error,
                image_urls: msg.image_urls.clone(),
            })),
        });
    } else {
        if let Some(reasoning) = &msg.reasoning
            && !reasoning.is_empty()
        {
            parts.push(MessagePart {
                part: Some(message_part::Part::Reasoning(reasoning.clone())),
            });
        }
        if !msg.text.is_empty() || msg.tool_calls.is_empty() {
            parts.push(MessagePart {
                part: Some(message_part::Part::Text(msg.text.clone())),
            });
        }
        for tc in &msg.tool_calls {
            parts.push(MessagePart {
                part: Some(message_part::Part::ToolCall(ToolCallPart {
                    id: tc.id.clone(),
                    name: tc.name.clone(),
                    arguments_json: tc.arguments_json.clone(),
                })),
            });
        }
    }
    ConversationMessage {
        role: role as i32,
        parts,
        phase: String::new(),
    }
}

/// Convenience helper for building a protobuf [`ToolCallPart`].
pub fn make_tool_call_part(id: &str, name: &str, arguments_json: &str) -> ToolCallPart {
    ToolCallPart {
        id: id.to_owned(),
        name: name.to_owned(),
        arguments_json: arguments_json.to_owned(),
    }
}

#[cfg(all(test, feature = "test-server"))]
#[path = "lib_tests.rs"]
mod tests;
