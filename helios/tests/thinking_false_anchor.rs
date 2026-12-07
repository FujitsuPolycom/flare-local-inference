/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#![cfg(all(feature = "server", feature = "runtime-core"))]

//! End-to-end multi-turn prefix-cache anchor retention tests across `OutputStart` variants,
//! stripped `enable_thinking=false` reasoning wrappers, non-stripped `Content` templates,
//! programmatic encoders (`DeepseekV4`/`V41`, `TmlV0`), segmented `XtmlThink`, and KV preemption.

use flare_helios::{frontend, model, scheduler};
use flare_helios::{
    cache::Fence,
    execution::{CompletionRecord, ExecutionTiming, GraphDescriptor, GraphKind, SamplingMode},
    frontend::{
        Asset, Frontend, FrontendAssets, FrontendSettings, PromptEncoder, TemplateEncoding,
        TokenizerSettings,
    },
    grammar::GrammarCompiler,
    model::{
        ModelConfig,
        contract::{ReasoningParser, ReasoningParserKind, ToolParser, ToolParserKind},
    },
    output::tagged::OutputStart,
    scheduler::{
        PolicyConfig, RequestHandle, RequestPhase, RequestScheduler, RequestSpec,
        SchedulerCapabilities, SchedulerLimits, ScheduledStep,
    },
    server::{PreparedRequest, prepare_request},
};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::sync::atomic::{AtomicU64, Ordering};
use tokenizers::{AddedToken, Tokenizer};

#[path = "support/frontend.rs"]
mod support;

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

const SPECIAL_TOKENS: &[&str] = &[
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<bos>",
    "<eos>",
    "<|turn>",
    "<turn|>",
    "<|think|>",
    "<|channel>",
    "<channel|>",
    "<|tool_call>",
    "<tool_call|>",
    "<|tool_response>",
    "<tool_response|>",
    "<|start|>",
    "<|message|>",
    "<|eom|>",
    "<|eot|>",
    "<|open|>",
    "<|close|>",
    "<|sep|>",
    "<|end_of_msg|>",
    "<|media_pad|>",
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<｜System｜>",
    "<｜User｜>",
    "<｜Assistant｜>",
    "<｜deepseek_image｜>",
    "<|begin_of_text|>",
    "<|message_model|>",
    "<|message_user|>",
    "<|message_system|>",
    "<|message_tool|>",
    "<|content_text|>",
    "<|content_thinking|>",
    "<|content_invoke_tool_json|>",
    "<|content_invoke_tool_text|>",
    "<|content_tool_error|>",
    "<|content_xml|>",
    "<|content_image|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
];

const ADDED_NON_SPECIAL_TOKENS: &[&str] = &[
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<mm:think>",
    "</mm:think>",
    "｜DSML｜",
];

struct Harness {
    frontend: Frontend,
    compiler: GrammarCompiler,
    config: ModelConfig,
}

impl Harness {
    fn jinja(
        template: &str,
        encoding: TemplateEncoding,
        contract_name: &str,
        eos_token: &str,
    ) -> Self {
        Self::jinja_with_bpe(template, encoding, contract_name, eos_token, true, &[])
    }

    fn jinja_with_bpe(
        template: &str,
        encoding: TemplateEncoding,
        contract_name: &str,
        eos_token: &str,
        use_regex: bool,
        merges: &[(&str, &str)],
    ) -> Self {
        Self::build(
            PromptEncoder::Jinja,
            Some(template),
            encoding,
            Map::new(),
            contract_name,
            eos_token,
            use_regex,
            merges,
        )
    }

    fn native(
        encoder: PromptEncoder,
        defaults: Map<String, Value>,
        contract_name: &str,
        eos_token: &str,
    ) -> Self {
        Self::build(
            encoder,
            None,
            TemplateEncoding::Text,
            defaults,
            contract_name,
            eos_token,
            true,
            &[],
        )
    }

    fn build(
        encoder: PromptEncoder,
        template: Option<&str>,
        encoding: TemplateEncoding,
        mut defaults: Map<String, Value>,
        contract_name: &str,
        eos_token: &str,
        use_regex: bool,
        merges: &[(&str, &str)],
    ) -> Self {
        defaults
            .entry("add_generation_prompt")
            .or_insert(Value::Bool(true));
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "flare-thinking-false-anchor-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let mut alphabet: Vec<_> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
            .into_iter()
            .collect();
        alphabet.sort_unstable();
        let mut vocab: tokenizers::models::bpe::Vocab = alphabet
            .into_iter()
            .enumerate()
            .map(|(idx, ch)| (ch.to_string(), idx as u32))
            .collect();
        let bpe_merges: Vec<(String, String)> = merges
            .iter()
            .map(|&(a, b)| {
                vocab.insert(format!("{a}{b}"), vocab.len() as u32);
                (a.to_owned(), b.to_owned())
            })
            .collect();
        let mut tokenizer = Tokenizer::new(
            tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocab, bpe_merges)
                .build()
                .unwrap(),
        );
        tokenizer.with_pre_tokenizer(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, use_regex, false),
        ));
        tokenizer.with_decoder(Some(
            tokenizers::decoders::byte_level::ByteLevel::default(),
        ));
        tokenizer
            .add_special_tokens(
                SPECIAL_TOKENS
                    .iter()
                    .map(|t| AddedToken::from(*t, true))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        tokenizer
            .add_tokens(
                ADDED_NON_SPECIAL_TOKENS
                    .iter()
                    .map(|t| AddedToken::from(*t, false))
                    .collect::<Vec<_>>(),
            )
            .unwrap();

        let write_asset = |name: &str, bytes: &[u8]| -> Asset {
            let path = dir.join(name);
            std::fs::write(&path, bytes).unwrap();
            Asset {
                path,
                sha256: format!("{:x}", Sha256::digest(bytes)),
                range: None,
            }
        };

        let tokenizer_bytes = tokenizer.to_string(false).unwrap();
        let tokenizer_asset = write_asset("tokenizer.json", tokenizer_bytes.as_bytes());
        let chat_template = template.map(|src| write_asset("chat_template.jinja", src.as_bytes()));
        let eos_id = tokenizer.token_to_id(eos_token).unwrap();
        let placeholder_id = tokenizer.token_to_id("<｜deepseek_image｜>").unwrap();

        let settings = FrontendSettings {
            prompt_encoder: encoder,
            image_placeholder_token_id: Some(placeholder_id),
            tokenizer: TokenizerSettings::default(),
            eos_token_ids: vec![eos_id],
            template_encoding: encoding,
            image: None,
        };

        let mut contract = support::contract("qwen38");
        contract.vision = model::VisionCapabilities::disabled();
        contract.frontend = if contract_name == "inkling2" {
            let raw: Value = serde_json::from_slice(
                &std::fs::read(
                    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                        .join("tests/support/contracts/inkling2_frontend.json"),
                )
                .unwrap(),
            )
            .unwrap();
            serde_json::from_value(raw["text"].clone()).unwrap()
        } else if contract_name == "muse_spark" {
            let mut fe = support::frontend_contract("qwen38");
            fe.assistant_marker = "<|start|>assistant".into();
            fe.message_end_markers = vec!["<|eom|>".into(), "<|eot|>".into()];
            fe.prefix_boundary = None;
            fe.tools = Some(ToolParser {
                kind: ToolParserKind::Atem,
                wrapping_newlines: 0,
                tag_separator: String::new(),
                open: String::new(),
                close: String::new(),
            });
            fe.reasoning = Some(ReasoningParser {
                kind: ReasoningParserKind::RecipientHeaders,
                open: "<|start|>assistant to=self<|message|>".into(),
                close: "<|eom|>".into(),
                wrapping_newlines: 0,
                terminal_markers: vec![],
            });
            fe
        } else {
            support::frontend_contract(contract_name)
        };
        contract.frontend.image_preparation = None;
        contract.frontend.image_layout = None;
        contract.frontend.image_tokens = None;
        contract.frontend.position_dimensions = 0;
        contract.frontend.rejected_tokens.clear();

        let mut frontend = Frontend::load_with_settings(
            FrontendAssets {
                tokenizer: tokenizer_asset,
                tokens: TokenizerSettings::default(),
                chat_template,
            },
            defaults,
            &settings,
        )
        .unwrap();
        let controls = model::declared_control_tokens(&frontend, &contract.frontend).unwrap();
        frontend = frontend.with_controls(controls);
        std::fs::remove_dir_all(&dir).unwrap();

        let mut config = support::model_config(contract);
        config.eos_token_ids = vec![eos_id];
        config.limits.max_sequence_tokens = 32768;
        config.limits.prefill_chunk_size = 4096;
        let delimiters =
            model::reasoning_delimiter_tokens(&frontend, &config.contract.frontend).unwrap();
        let compiler = GrammarCompiler::new(
            frontend.tokenizer(),
            config.contract.vocabulary,
            &config.eos_token_ids,
            &delimiters,
        )
        .unwrap();
        Self {
            frontend,
            compiler,
            config,
        }
    }

    fn prepare(&self, mut body: Value) -> PreparedRequest {
        body.as_object_mut()
            .unwrap()
            .insert("model".into(), self.config.model_id.clone().into());
        prepare_request(&self.frontend, None, &self.compiler, &self.config, body).unwrap()
    }
}

fn build_scheduler(pages: u32, snapshots: u32, extra_work_fraction: f64) -> RequestScheduler {
    let limits = SchedulerLimits {
        max_active: 4,
        request_slots: 4,
        max_sequence_tokens: 32768,
        prefill_chunk_size: 4096,
        pages,
        snapshots,
    };
    let capabilities = SchedulerCapabilities {
        completion_token_capacity: 16,
        vocabulary: 248320,
        page_tokens: 64,
        vision: model::VisionCapabilities::disabled(),
        draft_pages_per_request: 0,
        completion_inputs: vec![],
        speculative_allocations: vec![],
        state_rows_per_request: Some(1),
        core_parameters: vec![],
    };
    let mut scheduler = RequestScheduler::new([7; 32], limits, capabilities).unwrap();
    let prefill_caps = [128usize, 256, 512, 1024, 2048, 4096];
    scheduler.prefill_graphs(&prefill_caps).unwrap();
    let mut descriptors = Vec::new();
    let mut push_desc = |name: String, kind: GraphKind, batch: usize, tokens: usize, ns: u64| {
        descriptors.push(GraphDescriptor {
            confidence_width: 0,
            draft_tokens: 0,
            name,
            kind,
            sampling_mode: SamplingMode::General,
            handle: descriptors.len() + 1,
            batch_capacity: batch,
            token_capacity: tokens,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: ns,
            input_bindings: vec![],
            tuned_bindings: vec![],
        });
    };
    for &(cap, ns) in &[
        (128usize, 100_000u64),
        (256, 120_000),
        (512, 165_000),
        (1024, 260_000),
        (2048, 450_000),
        (4096, 700_000),
    ] {
        push_desc(format!("prefill_{cap}"), GraphKind::Prefill, 1, cap, ns);
    }
    for kind in [
        GraphKind::Init,
        GraphKind::Restore,
        GraphKind::Snapshot,
        GraphKind::Decode,
        GraphKind::Resume,
    ] {
        let ns = if kind == GraphKind::Snapshot {
            4_000
        } else {
            20_000
        };
        for batch in [1usize, 2, 4] {
            push_desc(
                format!("{kind:?}_b{batch}"),
                kind,
                batch,
                1,
                ns * batch as u64,
            );
        }
    }
    scheduler.graph_durations(&descriptors).unwrap();
    scheduler
        .configure_policy(PolicyConfig {
            checkpoint_extra_work_fraction: extra_work_fraction,
            ..Default::default()
        })
        .unwrap();

    // Record measured GPU timings so prefill split budgeting and snapshot copy budgeting are active:
    // for example, 256 tok = 120 us, splitting 240 tok at 225 costs 120 + 100 - 120 = +100 us (+83%);
    // 1024 tok = 260 us, splitting 900 tok at 885 costs 260 + 100 - 260 = +100 us (+38%);
    // 4096 tok = 700 us, splitting 2800 tok at 2785 costs (450 + 260) + 100 - 700 = +110 us (+15.7%).
    for (cap, ns) in [
        (128, 100_000u64),
        (256, 120_000),
        (512, 165_000),
        (1024, 260_000),
        (2048, 450_000),
        (4096, 700_000),
    ] {
        observe(&mut scheduler, GraphKind::Prefill, cap, ns);
    }
    for kind in [
        GraphKind::Init,
        GraphKind::Restore,
        GraphKind::Snapshot,
        GraphKind::Decode,
        GraphKind::Resume,
    ] {
        let ns = if kind == GraphKind::Snapshot {
            4_000
        } else {
            20_000
        };
        observe(&mut scheduler, kind, 1, ns);
    }
    scheduler
}

fn observe(scheduler: &mut RequestScheduler, kind: GraphKind, tokens: usize, nanos: u64) {
    let mut gpu_ns = [None; 16];
    gpu_ns[0] = Some(nanos);
    scheduler.observe_execution(
        &ScheduledStep {
            draft_tokens: 0,
            kind,
            batch_capacity: 1,
            token_capacity: tokens,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![],
            requires_feedback: false,
        },
        ExecutionTiming {
            gpu_ns,
            readiness: None,
            wall_ns: nanos,
            queued: false,
        },
    );
}

fn spec_from_prepared(prepared: &PreparedRequest, max_new_tokens: u32, growable: bool) -> RequestSpec {
    RequestSpec {
        prompt: prepared.prompt.tokens.clone(),
        message_boundaries: prepared.prompt.message_boundaries.clone(),
        conditioning: prepared.prompt.conditioning.clone(),
        max_new_tokens,
        grammar_constrained: prepared.prompt.grammar.is_some(),
        prompt_logprobs: prepared.prompt.prompt_logprobs,
        growable_output: growable,
        preserve_message_anchor: prepared.prompt.preserve_message_anchor,
    }
}

/// Runs one scheduled step to completion, returning its `GraphKind`.
fn step_once(
    scheduler: &mut RequestScheduler,
    next_fence: &mut u64,
    decode_token: u32,
    max_new_tokens: u32,
) -> GraphKind {
    let plan = scheduler.plan().expect("scheduler must have a runnable plan");
    let kind = plan.kind;
    let fence = Fence(*next_fence);
    *next_fence += 1;
    scheduler.commit(&plan, fence).unwrap();

    let mut records = vec![CompletionRecord::default(); 4];
    for lane in &plan.lanes {
        let req = scheduler.request(lane.request).unwrap();
        let end = lane.start_position + lane.tokens as u64;
        let emitted = match kind {
            GraphKind::Prefill => usize::from(end == req.prompt_tokens as u64),
            GraphKind::Decode | GraphKind::Resume => 1,
            _ => 0,
        };
        let generated = req.generated_tokens + emitted as u32;
        records[lane.request.slot as usize] = CompletionRecord {
            generation: lane.request.generation as i64,
            submission_sequence: fence.0 as i64,
            consumed_tokens: end as i64,
            generated_tokens: generated as i64,
            token_id: if emitted > 0 {
                i64::from(decode_token)
            } else {
                -1
            },
            status: if emitted > 0 && generated >= max_new_tokens {
                2
            } else {
                1
            },
            ..Default::default()
        };
    }
    let dur = plan.estimated_duration_ns().max(1_000);
    let mut gpu_ns = [None; 16];
    gpu_ns[0] = Some(dur);
    scheduler
        .complete(
            fence,
            &records,
            ExecutionTiming {
                gpu_ns,
                readiness: None,
                wall_ns: dur,
                queued: false,
            },
        )
        .unwrap();
    kind
}

/// Runs `handle` to completion and returns `(reused_prompt_tokens, prefill_steps)`.
fn run_request_to_finish(
    scheduler: &mut RequestScheduler,
    handle: RequestHandle,
    next_fence: &mut u64,
    decode_token: u32,
    max_new_tokens: u32,
) -> (u64, usize) {
    let reused = scheduler.request(handle).unwrap().reused_prompt_tokens();
    let mut prefill_steps = 0usize;
    for _ in 0..1024 {
        if scheduler.request(handle).unwrap().phase == RequestPhase::Finishing {
            scheduler.finish(handle).unwrap();
            return (reused, prefill_steps);
        }
        if step_once(scheduler, next_fence, decode_token, max_new_tokens) == GraphKind::Prefill {
            prefill_steps += 1;
        }
    }
    panic!("request did not finish within 1024 steps");
}

/// Qwen3.5 / Qwen3.8 style ChatML template (`preserve_thinking=false`):
/// - `add_generation_prompt=true` emits `<think>\n\n</think>\n\n` when `enable_thinking=false`
///   and `<think>\n` when `enable_thinking=true` (default).
/// - Historical assistant turns prior to the last user query strip the `<think>...</think>` block,
///   rendering `<|im_start|>assistant\n{{ m.content }}<|im_end|>\n`.
const QWEN35_STRIPPING_TEMPLATE: &str = concat!(
    "{%- set ns = namespace(last_user=0) -%}",
    "{%- for m in messages -%}",
    "{%- if m.role == 'user' -%}{%- set ns.last_user = loop.index0 -%}{%- endif -%}",
    "{%- endfor -%}",
    "{%- for m in messages -%}",
    "{%- if m.role == 'assistant' -%}",
    "{%- if loop.index0 > ns.last_user and m.reasoning_content is defined and m.reasoning_content -%}",
    "<|im_start|>assistant\n<think>\n{{ m.reasoning_content }}\n</think>\n\n{{ m.content }}<|im_end|>\n",
    "{%- else -%}",
    "<|im_start|>assistant\n{{ m.content }}<|im_end|>\n",
    "{%- endif -%}",
    "{%- else -%}",
    "<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n",
    "{%- endif -%}{%- mark -%}",
    "{%- endfor -%}",
    "{%- if add_generation_prompt -%}",
    "<|im_start|>assistant\n",
    "{% if enable_thinking is defined and enable_thinking is false -%}",
    "<think>\n\n</think>\n\n",
    "{%- else -%}",
    "<think>\n",
    "{%- endif -%}",
    "{%- endif -%}",
);

/// Gemma 4 12B/26B-A4B/31B style template:
/// - `enable_thinking` defaults to `false` and appends `<|channel>thought\n<channel|>` on
///   `add_generation_prompt=true`, while historical assistant turns omit empty thought channels.
const GEMMA4_LARGE_TEMPLATE: &str = concat!(
    "{%- set enable_thinking = enable_thinking | default(false) -%}",
    "<bos>",
    "{%- if enable_thinking -%}<|turn>system\n<|think|>\n<turn|>\n{%- mark -%}{%- endif -%}",
    "{%- for m in messages -%}",
    "{%- if m.role == 'assistant' -%}",
    "<|turn>model\n{{ m.content }}<turn|>\n",
    "{%- else -%}",
    "<|turn>{{ m.role }}\n{{ m.content }}<turn|>\n",
    "{%- endif -%}{%- mark -%}",
    "{%- endfor -%}",
    "{%- if add_generation_prompt -%}",
    "<|turn>model\n",
    "{% if not enable_thinking -%}<|channel>thought\n<channel|>{%- endif -%}",
    "{%- endif -%}",
);

/// Nemotron-H style template:
/// - `enable_thinking=false` appends `<think></think>` in the generation prompt, while
///   `truncate_history_thinking=true` (default) strips `<think></think>` on prior assistant turns.
const NEMOTRON_H_TEMPLATE: &str = concat!(
    "{%- set enable_thinking = enable_thinking if enable_thinking is defined else true -%}",
    "{%- for m in messages -%}",
    "<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- mark -%}",
    "{%- endfor -%}",
    "{%- if add_generation_prompt -%}",
    "{%- if enable_thinking -%}<|im_start|>assistant\n<think>\n",
    "{%- else -%}<|im_start|>assistant\n<think></think>{%- endif -%}",
    "{%- endif -%}",
);

fn payload_of_bytes(turn: usize, target_bytes: usize) -> String {
    let seed = format!("turn-{turn}-segment-");
    seed.repeat(target_bytes.div_ceil(seed.len()))[..target_bytes].to_owned()
}

#[test]
fn multi_turn_closed_reasoning_preserves_anchor_across_short_medium_and_long_deltas() {
    let qwen = Harness::jinja(
        QWEN35_STRIPPING_TEMPLATE,
        TemplateEncoding::Text,
        "qwen38",
        "<|im_end|>",
    );
    let gemma = Harness::jinja(
        GEMMA4_LARGE_TEMPLATE,
        TemplateEncoding::Text,
        "gemma4",
        "<eos>",
    );
    let nemotron = Harness::jinja(
        NEMOTRON_H_TEMPLATE,
        TemplateEncoding::Text,
        "nemotron_h",
        "<|im_end|>",
    );

    // Byte-level tokenizer without merges produces 1 token per payload byte.
    // Exercise short (<=512 tok), medium (~900 tok), and long (~2,600 tok) per-turn deltas
    // across Turns 1 -> 4 under BOTH enable_thinking=true and enable_thinking=false.
    for (family_label, harness, modes) in [
        ("qwen35", &qwen, &[false, true][..]),
        ("gemma4_large", &gemma, &[false][..]),
        ("nemotron_h", &nemotron, &[false, true][..]),
    ] {
        for with_system in [false, true] {
            for &enable_thinking in modes {
                for (delta_label, user_bytes, reply_bytes) in [
                    ("short_le_512", 180usize, 60usize),
                    ("medium_around_900", 720, 140),
                    ("long_around_2600", 2200, 320),
                ] {
                    let mut scheduler = build_scheduler(1024, 32, 0.05);
                    let mut next_fence = 1u64;
                    let mut messages: Vec<Value> = if with_system {
                        vec![json!({
                            "role": "system",
                            "content": "You are a concise technical assistant."
                        })]
                    } else {
                        Vec::new()
                    };
                    let mut prev_anchor = 0usize;

                    for turn in 1..=4usize {
                        messages.push(json!({
                            "role": "user",
                            "content": payload_of_bytes(turn, user_bytes),
                        }));
                        let prepared = harness.prepare(json!({
                            "messages": messages,
                            "chat_template_kwargs": { "enable_thinking": enable_thinking },
                            "max_tokens": 4,
                        }));
                        let expected_start = if enable_thinking {
                            OutputStart::Reasoning
                        } else {
                            OutputStart::Content
                        };
                        assert_eq!(
                            prepared.output.content.start, expected_start,
                            "{family_label} sys={with_system} thinking={enable_thinking} {delta_label} turn={turn}"
                        );

                        let current_anchor = *prepared
                            .prompt
                            .message_boundaries
                            .last()
                            .expect("conversation turn must record a complete-message boundary");
                        assert!(current_anchor < prepared.prompt.tokens.len());
                        if delta_label == "short_le_512" && turn == 1 {
                            assert!(
                                prepared.prompt.tokens.len() <= 512,
                                "short turn-1 prompt must stay <=512 tokens (got {})",
                                prepared.prompt.tokens.len()
                            );
                        }

                        let handle = scheduler
                            .admit(spec_from_prepared(&prepared, 4, true))
                            .unwrap();
                        let (reused, _prefill_steps) =
                            run_request_to_finish(&mut scheduler, handle, &mut next_fence, 65, 4);

                        if turn == 1 {
                            assert_eq!(reused, 0);
                        } else {
                            assert_eq!(
                                reused, prev_anchor as u64,
                                "{family_label} sys={with_system} thinking={enable_thinking} {delta_label} turn={turn}: expected exact prefix reuse of prior anchor {prev_anchor}, got {reused}"
                            );
                        }
                        assert!(
                            prepared.prompt.preserve_message_anchor,
                            "{family_label} sys={with_system} thinking={enable_thinking} {delta_label} turn={turn} must preserve message anchor"
                        );

                        prev_anchor = current_anchor;
                        // Client appends assistant content without reasoning_content on Turn k+1.
                        messages.push(json!({
                            "role": "assistant",
                            "content": payload_of_bytes(turn * 10, reply_bytes),
                        }));
                    }
                }
            }
        }
    }

    // Strict zero-fraction opt-out still enforces zero-split fallback to prompt_tokens even when
    // preserve_message_anchor is true on enable_thinking=false.
    let mut zero_scheduler = build_scheduler(512, 16, 0.0);
    let mut fence = 1u64;
    let prepared = qwen.prepare(json!({
        "messages": [{"role": "user", "content": payload_of_bytes(1, 200)}],
        "chat_template_kwargs": { "enable_thinking": false },
        "max_tokens": 2,
    }));
    assert!(prepared.prompt.preserve_message_anchor);
    let handle = zero_scheduler
        .admit(spec_from_prepared(&prepared, 2, true))
        .unwrap();
    let (_reused, prefill_steps) =
        run_request_to_finish(&mut zero_scheduler, handle, &mut fence, 65, 2);
    assert_eq!(
        prefill_steps, 1,
        "checkpoint_extra_work_fraction=0.0 must not split prefill"
    );
}

#[test]
fn plain_content_and_literal_marker_spellings_avoid_unnecessary_prefill_splits() {
    // 1. Plain ChatML template with no reasoning wrapper in the generation prompt.
    let plain_chatml = Harness::jinja(
        concat!(
            "{%- for m in messages -%}",
            "<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- mark -%}",
            "{%- endfor -%}",
            "{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}",
        ),
        TemplateEncoding::Text,
        "qwen38",
        "<|im_end|>",
    );

    // 2. Gemma 4 E2B/E4B style template (no empty thought channel when thinking is disabled)
    //    and Gemma 4 12B+ when enable_thinking=true (generation prompt ends at `<|turn>model\n`).
    let gemma_small = Harness::jinja(
        concat!(
            "<bos>",
            "{%- for m in messages -%}",
            "{%- if m.role == 'assistant' -%}<|turn>model\n{{ m.content }}<turn|>\n",
            "{%- else -%}<|turn>{{ m.role }}\n{{ m.content }}<turn|>\n{%- endif -%}{%- mark -%}",
            "{%- endfor -%}",
            "{%- if add_generation_prompt -%}<|turn>model\n{%- endif -%}",
        ),
        TemplateEncoding::Text,
        "gemma4",
        "<eos>",
    );
    let gemma_large = Harness::jinja(
        GEMMA4_LARGE_TEMPLATE,
        TemplateEncoding::Text,
        "gemma4",
        "<eos>",
    );

    for (label, harness, kwargs) in [
        ("plain_chatml", &plain_chatml, json!({})),
        ("gemma4_e2b_e4b_false", &gemma_small, json!({"enable_thinking": false})),
        ("gemma4_large_thinking_true", &gemma_large, json!({"enable_thinking": true})),
    ] {
        let mut scheduler = build_scheduler(512, 16, 0.05);
        let mut next_fence = 1u64;
        let mut messages = vec![];
        let mut prev_prompt_len = 0usize;

        for turn in 1..=4usize {
            messages.push(json!({
                "role": "user",
                "content": payload_of_bytes(turn, 180),
            }));
            let prepared = harness.prepare(json!({
                "messages": messages,
                "chat_template_kwargs": kwargs,
                "max_tokens": 2,
            }));
            assert_eq!(prepared.output.content.start, OutputStart::Content, "{label}");
            assert!(
                !prepared.prompt.preserve_message_anchor,
                "{label} turn={turn}: non-stripped Content template must keep preserve_message_anchor=false"
            );

            let prompt_len = prepared.prompt.tokens.len();
            let handle = scheduler
                .admit(spec_from_prepared(&prepared, 2, true))
                .unwrap();
            let (reused, prefill_steps) =
                run_request_to_finish(&mut scheduler, handle, &mut next_fence, 66, 2);

            // Because splitting ~200 uncached tokens at raw_anchor costs +100 us > 5% * 120 us (6 us),
            // each turn runs in ONE unsplit prefill step (zero unnecessary mark-split work!), and
            // Turn k+1 reuses Turn k's zero-split prompt-end checkpoint (`prev_prompt_len`)!
            assert_eq!(
                prefill_steps, 1,
                "{label} turn={turn}: expected 1 unsplit prefill step, got {prefill_steps}"
            );
            if turn == 1 {
                assert_eq!(reused, 0);
            } else {
                assert!(
                    reused >= prev_prompt_len as u64,
                    "{label} turn={turn}: expected prefix reuse >= {prev_prompt_len}, got {reused}"
                );
            }

            prev_prompt_len = prompt_len;
            messages.push(json!({
                "role": "assistant",
                "content": payload_of_bytes(turn * 10, 40),
            }));
        }
    }

    // Literal `</think>` spelled inside user content or continued assistant content must not trigger
    // preserve_message_anchor on a template that wrote no reasoning close delimiter.
    let user_spelled = plain_chatml.prepare(json!({
        "messages": [{"role": "user", "content": "Explain <think> and </think> tags."}],
        "max_tokens": 4,
    }));
    assert!(!user_spelled.prompt.preserve_message_anchor);

    let assistant_spelled = plain_chatml.prepare(json!({
        "messages": [
            {"role": "user", "content": "Quote the closing tag."},
            {"role": "assistant", "content": "The tag is </think> in text"}
        ],
        "continue_final_message": true,
        "max_tokens": 4,
    }));
    assert_eq!(assistant_spelled.output.content.start, OutputStart::Content);
    assert!(!assistant_spelled.prompt.preserve_message_anchor);
}

#[test]
fn sibling_output_starts_and_encoders_match_prefix_divergence_contract() {
    // 1. DeepSeek V4 & V4.1:
    //    - `enable_thinking=false` (`OutputStart::Content`, `<｜Assistant｜></think>`) -> true
    //    - `enable_thinking=false` + `tool_choice="required"` (`OutputStart::ToolBody`,
    //      `<｜Assistant｜></think>\n\n<｜DSML｜...calls>\n`) -> true
    //      Verify Turn 1 (`enable_thinking=false` + `tool_choice="required"`, `OutputStart::ToolBody`)
    //      -> Turn 2 (`enable_thinking=false` + `tool_choice="auto"`, where the `<｜DSML｜...calls>\n`
    //      generation suffix after `</think>` diverges) hits exact `raw_anchor` prefix reuse!
    let tools = json!([{
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Look up a key",
            "parameters": { "type": "object", "properties": { "k": { "type": "string" } } }
        }
    }]);
    for (encoder, contract_name) in [
        (PromptEncoder::DeepseekV4, "deepseek4"),
        (PromptEncoder::DeepseekV41, "deepseek41"),
    ] {
        let ds = Harness::native(encoder, Map::new(), contract_name, "<｜end▁of▁sentence｜>");
        let content_off = ds.prepare(json!({
            "messages": [{"role": "user", "content": payload_of_bytes(1, 180)}],
            "tools": tools,
            "chat_template_kwargs": { "enable_thinking": false },
            "max_tokens": 4,
        }));
        assert_eq!(content_off.output.content.start, OutputStart::Content);
        assert!(content_off.prompt.preserve_message_anchor);

        let tool_body = ds.prepare(json!({
            "messages": [{"role": "user", "content": payload_of_bytes(1, 180)}],
            "tools": tools,
            "tool_choice": "required",
            "chat_template_kwargs": { "enable_thinking": false },
            "max_tokens": 4,
        }));
        assert_eq!(tool_body.output.content.start, OutputStart::ToolBody);
        assert!(tool_body.prompt.preserve_message_anchor);

        let mut scheduler = build_scheduler(512, 16, 0.05);
        let mut fence = 1u64;
        let turn1_anchor = *tool_body.prompt.message_boundaries.last().unwrap();
        let h1 = scheduler.admit(spec_from_prepared(&tool_body, 2, true)).unwrap();
        let (reused1, _) = run_request_to_finish(&mut scheduler, h1, &mut fence, 65, 2);
        assert_eq!(reused1, 0);

        // Turn 2 stays in `enable_thinking=false` (`tool_choice="auto"`) after a direct reply;
        // Turn 1's `<｜Assistant｜></think>\n\n<｜DSML｜...calls>\n` generation suffix diverges
        // right after `</think>`, so Turn 2 relies on `turn1_anchor` having been preserved.
        let turn2_off = ds.prepare(json!({
            "messages": [
                {"role": "user", "content": payload_of_bytes(1, 180)},
                {"role": "assistant", "content": "Result"},
                {"role": "user", "content": payload_of_bytes(2, 180)}
            ],
            "tools": tools,
            "chat_template_kwargs": { "enable_thinking": false },
            "max_tokens": 4,
        }));
        assert_eq!(turn2_off.output.content.start, OutputStart::Content);
        assert!(turn2_off.prompt.preserve_message_anchor);
        let h2 = scheduler.admit(spec_from_prepared(&turn2_off, 2, true)).unwrap();
        let (reused2, _) = run_request_to_finish(&mut scheduler, h2, &mut fence, 65, 2);
        assert_eq!(reused2, turn1_anchor as u64, "{encoder:?}");
    }

    // 2. ATEM / RecipientHeaders (`OutputStart::RecipientHeader` & `OutputStart::RecipientFrame`):
    //    `<|start|>assistant` is a shared prefix of every assistant frame (`to=self`, `to=user`,
    //    `to=tool`), so `preserve_message_anchor` stays false and Turn 2 reuses Turn 1's unsplit
    //    prompt-end checkpoint (`<|start|>assistant`) even when `to=self` reasoning is stripped!
    let atem = Harness::jinja(
        concat!(
            "<|start|>system<|message|>System policy<|eot|>{%- mark -%}",
            "{%- for m in messages -%}",
            "{%- if m.role == 'assistant' -%}",
            "<|start|>assistant to=user<|message|>{{ m.content }}<|eot|>",
            "{%- else -%}",
            "<|start|>user<|message|>{{ m.content }}<|eot|>",
            "{%- endif -%}{%- mark -%}",
            "{%- endfor -%}",
            "{%- if add_generation_prompt -%}<|start|>assistant{%- endif -%}",
        ),
        TemplateEncoding::Text,
        "muse_spark",
        "<|eot|>",
    );

    let atem_turn1 = atem.prepare(json!({
        "messages": [{"role": "user", "content": payload_of_bytes(1, 180)}],
        "max_tokens": 2,
    }));
    assert_eq!(atem_turn1.output.content.start, OutputStart::RecipientHeader);
    assert!(!atem_turn1.prompt.preserve_message_anchor);

    let atem_frame = atem.prepare(json!({
        "messages": [{"role": "user", "content": payload_of_bytes(1, 180)}],
        "chat_template_kwargs": { "add_generation_prompt": false },
        "max_tokens": 2,
    }));
    assert_eq!(atem_frame.output.content.start, OutputStart::RecipientFrame);
    assert!(!atem_frame.prompt.preserve_message_anchor);

    let mut atem_sched = build_scheduler(512, 16, 0.05);
    let mut fence = 1u64;
    let atem_t1_len = atem_turn1.prompt.tokens.len();
    let h1 = atem_sched.admit(spec_from_prepared(&atem_turn1, 2, true)).unwrap();
    let (_, steps1) = run_request_to_finish(&mut atem_sched, h1, &mut fence, 65, 2);
    assert_eq!(steps1, 1);
    let atem_turn2 = atem.prepare(json!({
        "messages": [
            {"role": "user", "content": payload_of_bytes(1, 180)},
            {"role": "assistant", "content": "Direct reply after stripped to=self thought"},
            {"role": "user", "content": payload_of_bytes(2, 180)}
        ],
        "max_tokens": 2,
    }));
    let h2 = atem_sched.admit(spec_from_prepared(&atem_turn2, 2, true)).unwrap();
    let (reused_atem, _) = run_request_to_finish(&mut atem_sched, h2, &mut fence, 65, 2);
    assert_eq!(reused_atem, atem_t1_len as u64);

    // 3. TMLv0 / ContentHeaders (`PromptEncoder::TmlV0`, `OutputStart::RecipientFrame`):
    //    TMLv0 emits no generation-prompt suffix after `<|end_message|>`, so `prompt_tokens` IS the
    //    exact end of the final user message and `preserve_message_anchor` must remain false under
    //    both `enable_thinking=true` and `enable_thinking=false`.
    let tml = Harness::native(
        PromptEncoder::TmlV0,
        Map::new(),
        "inkling2",
        "<|content_model_end_sampling|>",
    );
    for enable_thinking in [false, true] {
        let mut tml_sched = build_scheduler(512, 16, 0.05);
        let mut fence = 1u64;
        let t1 = tml.prepare(json!({
            "messages": [
                {"role": "system", "content": "Instructions"},
                {"role": "user", "content": payload_of_bytes(1, 180)}
            ],
            "chat_template_kwargs": { "enable_thinking": enable_thinking },
            "max_tokens": 2,
        }));
        assert_eq!(t1.output.content.start, OutputStart::RecipientFrame);
        assert!(!t1.prompt.preserve_message_anchor);
        let t1_len = t1.prompt.tokens.len();
        let h1 = tml_sched.admit(spec_from_prepared(&t1, 2, true)).unwrap();
        let (_, steps1) = run_request_to_finish(&mut tml_sched, h1, &mut fence, 65, 2);
        assert_eq!(steps1, 1, "TMLv0 must not split before the final user message");

        let t2 = tml.prepare(json!({
            "messages": [
                {"role": "system", "content": "Instructions"},
                {"role": "user", "content": payload_of_bytes(1, 180)},
                {"role": "assistant", "content": "Answer"},
                {"role": "user", "content": payload_of_bytes(2, 180)}
            ],
            "chat_template_kwargs": { "enable_thinking": enable_thinking },
            "max_tokens": 2,
        }));
        assert!(!t2.prompt.preserve_message_anchor);
        let h2 = tml_sched.admit(spec_from_prepared(&t2, 2, true)).unwrap();
        let (reused_tml, _) = run_request_to_finish(&mut tml_sched, h2, &mut fence, 65, 2);
        assert_eq!(reused_tml, t1_len as u64);
    }

    // 4. Segmented `XtmlThink` (`TemplateEncoding::TokenSegments`):
    //    Emit multi-segment `open()` / `close()` / `end_message()` headers matching
    //    `fixtures/templates/kimi3/chat_template.jinja:4-20` on a `ByteLevel` BPE tokenizer whose
    //    merge `("\"", "a") -> "\"a"` crosses the `"=\""` / `"assistant"` segment boundary, plus
    //    exercise `name`-attributed assistant continuations on both this fixture and the checked-in
    //    `kimi3` / `kimi31` templates.
    let xtml_template = concat!(
        "{%- set ns = namespace(segments=[]) -%}",
        "{%- macro emit(text, special=false) -%}",
        "{%- if text | string -%}",
        "{%- set ns.segments = ns.segments + [{'text': text | string, 'allow_special': special}] -%}",
        "{%- endif -%}",
        "{%- endmacro -%}",
        "{%- macro open(tag, attrs=[]) -%}",
        "{{- emit('<|open|>', true) -}}{{- emit(tag) -}}",
        "{%- for key, value in attrs -%}",
        "{{- emit(' ' + key) -}}{{- emit('=\"') -}}{{- emit(value | string) -}}{{- emit('\"') -}}",
        "{%- endfor -%}",
        "{{- emit('<|sep|>', true) -}}",
        "{%- endmacro -%}",
        "{%- macro close(tag) -%}",
        "{{- emit('<|close|>', true) -}}{{- emit(tag) -}}{{- emit('<|sep|>', true) -}}",
        "{%- endmacro -%}",
        "{%- macro end_message() -%}{{- close('message') -}}{{- emit('<|end_of_msg|>', true) -}}{%- endmacro -%}",
        "{%- for m in messages -%}",
        "{%- set attrs = [('role', m.role)] -%}",
        "{%- if m.name is defined and m.name -%}{%- set attrs = attrs + [('name', m.name)] -%}{%- endif -%}",
        "{{- open('message', attrs) -}}",
        "{%- if m.role == 'assistant' -%}",
        "{%- if not (plain_assistant is defined and plain_assistant) -%}",
        "{{- open('think') -}}",
        "{%- if m.reasoning_content is defined and m.reasoning_content -%}{{- emit(m.reasoning_content) -}}{%- endif -%}",
        "{{- close('think') -}}",
        "{%- endif -%}",
        "{{- open('response') -}}{{- emit(m.content) -}}{{- close('response') -}}",
        "{%- else -%}",
        "{{- emit(m.content) -}}",
        "{%- endif -%}",
        "{{- end_message() -}}{%- mark ns.segments | length -%}",
        "{%- endfor -%}",
        "{%- if add_generation_prompt -%}",
        "{{- open('message', [('role', 'assistant')]) -}}",
        "{%- if enable_thinking is defined and enable_thinking is false -%}",
        "{{- open('think') -}}{{- close('think') -}}{{- open('response') -}}",
        "{%- elif plain_assistant is defined and plain_assistant -%}",
        "{%- else -%}",
        "{{- open('think') -}}",
        "{%- endif -%}",
        "{%- endif -%}",
        "{{- ns.segments | tojson(ensure_ascii=false) -}}",
    );
    let xtml = Harness::jinja_with_bpe(
        xtml_template,
        TemplateEncoding::TokenSegments,
        "kimi3",
        "<|end_of_msg|>",
        false,
        &[("\"", "a")],
    );
    let single_string_assistant_ids = xtml
        .frontend
        .encode(&xtml.config.contract.frontend.assistant_marker, false)
        .unwrap();

    // (a) Cross-segment BPE merge: single-string `syntax.assistant_marker` merges `"` + `a`,
    //     so its token sequence never appears in `prompt.tokens`, yet both open and closed
    //     reasoning generation prompts preserve the message anchor and Turn 2 reuses Turn 1's anchor.
    let xtml_open = xtml.prepare(json!({
        "messages": [{"role": "user", "content": payload_of_bytes(1, 180)}],
        "max_tokens": 4,
    }));
    assert!(
        !xtml_open
            .prompt
            .tokens
            .windows(single_string_assistant_ids.len())
            .any(|w| w == single_string_assistant_ids),
        "cross-segment BPE merge must diverge from single-string assistant_marker encoding"
    );
    assert_eq!(xtml_open.output.content.start, OutputStart::Reasoning);
    assert!(xtml_open.prompt.preserve_message_anchor);

    let xtml_closed = xtml.prepare(json!({
        "messages": [{"role": "user", "content": payload_of_bytes(1, 180)}],
        "chat_template_kwargs": { "enable_thinking": false },
        "max_tokens": 4,
    }));
    assert!(
        !xtml_closed
            .prompt
            .tokens
            .windows(single_string_assistant_ids.len())
            .any(|w| w == single_string_assistant_ids)
    );
    assert_eq!(xtml_closed.output.content.start, OutputStart::Content);
    assert!(xtml_closed.prompt.preserve_message_anchor);

    // (b) `name`-attributed assistant continuation (`continue_final_message=true`):
    //     `<|open|>message role="assistant" name="helper"<|sep|>` never contains
    //     `syntax.assistant_marker`, yet embeds `<|close|>think<|sep|>` in the open assistant turn.
    let named_cont_messages = json!([
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "name": "helper", "content": "Draft reply"}
    ]);
    let xtml_named_cont = xtml.prepare(json!({
        "messages": named_cont_messages,
        "continue_final_message": true,
        "max_tokens": 4,
    }));
    assert_eq!(xtml_named_cont.output.content.start, OutputStart::Content);
    assert!(xtml_named_cont.prompt.preserve_message_anchor);

    for real_template in [
        include_str!("fixtures/templates/kimi3/chat_template.jinja"),
        include_str!("fixtures/templates/kimi31/chat_template.jinja"),
    ] {
        let kimi = Harness::jinja_with_bpe(
            real_template,
            TemplateEncoding::TokenSegments,
            "kimi3",
            "<|end_of_msg|>",
            false,
            &[("\"", "a")],
        );
        let kimi_marker_ids = kimi
            .frontend
            .encode(&kimi.config.contract.frontend.assistant_marker, false)
            .unwrap();
        let kimi_named = kimi.prepare(json!({
            "messages": named_cont_messages,
            "continue_final_message": true,
            "max_tokens": 4,
        }));
        assert!(
            !kimi_named
                .prompt
                .tokens
                .windows(kimi_marker_ids.len())
                .any(|w| w == kimi_marker_ids)
        );
        assert_eq!(kimi_named.output.content.start, OutputStart::Content);
        assert!(kimi_named.prompt.preserve_message_anchor);
    }

    // (c) Multi-turn historical closed assistant turn followed by a plain open assistant turn:
    //     historical `<|close|>think<|sep|>` before `end_message()` must not leak into Turn 2's
    //     open assistant suffix.
    let xtml_hist_then_plain = xtml.prepare(json!({
        "messages": [
            {"role": "user", "content": "Turn 1"},
            {"role": "assistant", "content": "Turn 1 reply"},
            {"role": "user", "content": "Turn 2"}
        ],
        "chat_template_kwargs": { "plain_assistant": true },
        "max_tokens": 4,
    }));
    assert_eq!(xtml_hist_then_plain.output.content.start, OutputStart::Content);
    assert!(!xtml_hist_then_plain.prompt.preserve_message_anchor);

    // (d) Literal `reasoning.close` and `message_end_markers` spelled in ordinary user or
    //     continued-assistant text (`allow_special: false`) do not emit control tokens and must
    //     keep `preserve_message_anchor == false`.
    let xtml_plain_spelled = xtml.prepare(json!({
        "messages": [{
            "role": "user",
            "content": "Literal <|close|>think<|sep|> and <|close|>message<|sep|><|end_of_msg|> in ordinary text"
        }],
        "chat_template_kwargs": { "plain_assistant": true },
        "max_tokens": 4,
    }));
    assert_eq!(xtml_plain_spelled.output.content.start, OutputStart::Content);
    assert!(!xtml_plain_spelled.prompt.preserve_message_anchor);

    let xtml_cont_spelled = xtml.prepare(json!({
        "messages": [
            {"role": "user", "content": "Quote the XTML delimiter."},
            {"role": "assistant", "name": "helper", "content": "Literal <|close|>think<|sep|> in reply"}
        ],
        "continue_final_message": true,
        "chat_template_kwargs": { "plain_assistant": true },
        "max_tokens": 4,
    }));
    assert_eq!(xtml_cont_spelled.output.content.start, OutputStart::Content);
    assert!(!xtml_cont_spelled.prompt.preserve_message_anchor);
}

#[test]
fn kv_saturation_and_preemption_readmission_preserve_closed_reasoning_anchor() {
    let qwen = Harness::jinja(
        QWEN35_STRIPPING_TEMPLATE,
        TemplateEncoding::Text,
        "qwen38",
        "<|im_end|>",
    );

    // Tight 10-page pool (640 tokens total at 64 tokens/page).
    // Two concurrent growable requests each have ~206-token prompts (4 prompt pages + 1 initial output
    // page = 5 pages each on admission). Decoding past token 320 demands an 11th live page and preempts
    // the younger request, after which the survivor grows to 10 pages (~636 tokens) and evicts the
    // preempted request's pages before readmission.
    let mut scheduler = build_scheduler(10, 8, 0.05);
    let mut next_fence = 1u64;

    let turn1_a = qwen.prepare(json!({
        "messages": [{"role": "user", "content": payload_of_bytes(1, 180)}],
        "chat_template_kwargs": { "enable_thinking": false },
        "max_tokens": 430,
    }));
    let turn1_b = qwen.prepare(json!({
        "messages": [{"role": "user", "content": payload_of_bytes(99, 180)}],
        "chat_template_kwargs": { "enable_thinking": false },
        "max_tokens": 430,
    }));
    assert!(turn1_a.prompt.preserve_message_anchor);
    assert!(turn1_b.prompt.preserve_message_anchor);

    let h_a = scheduler.admit(spec_from_prepared(&turn1_a, 430, true)).unwrap();
    let h_b = scheduler.admit(spec_from_prepared(&turn1_b, 430, true)).unwrap();

    let mut generated_a = Vec::new();
    let mut generated_b = Vec::new();
    let mut outcome = None;
    for _ in 0..600 {
        let req_a = scheduler.request(h_a).unwrap();
        let req_b = scheduler.request(h_b).unwrap();
        if req_a.phase == RequestPhase::Finishing && req_a.preempted() {
            outcome = Some((h_a, h_b, &turn1_a, 1usize, generated_a.clone()));
            break;
        }
        if req_b.phase == RequestPhase::Finishing && req_b.preempted() {
            outcome = Some((h_b, h_a, &turn1_b, 99usize, generated_b.clone()));
            break;
        }
        step_once(&mut scheduler, &mut next_fence, 67, 430);
        generated_a.resize(scheduler.request(h_a).unwrap().generated_tokens as usize, 67u32);
        generated_b.resize(scheduler.request(h_b).unwrap().generated_tokens as usize, 67u32);
    }
    let (preempted, survivor, preempted_turn1, preempted_seed, generated_prefix) =
        outcome.expect("KV saturation must preempt one growable request");
    let preempted_anchor = *preempted_turn1.prompt.message_boundaries.last().unwrap();
    assert!(scheduler.stats().preemptions >= 1);
    scheduler.finish(preempted).unwrap();

    // Finish the surviving request across all 10 pages so the preempted request's earlier pages
    // are evicted and readmission must re-prefill from token 0 and re-capture `preempted_anchor`.
    while scheduler.request(survivor).unwrap().phase != RequestPhase::Finishing {
        step_once(&mut scheduler, &mut next_fence, 68, 430);
    }
    scheduler.finish(survivor).unwrap();

    // Readmit the preempted request with its preserve_message_anchor flag and original message
    // boundaries intact (matching Incoming::spec on preemption readmission).
    let rem = (430 - generated_prefix.len()).max(1) as u32;
    let mut readmit_spec = spec_from_prepared(preempted_turn1, rem, true);
    readmit_spec.prompt.extend_from_slice(&generated_prefix);
    assert!(readmit_spec.preserve_message_anchor);
    let h_readmit = scheduler.admit(readmit_spec).unwrap();
    let (reused_readmit, _) =
        run_request_to_finish(&mut scheduler, h_readmit, &mut next_fence, 67, rem);
    assert_eq!(reused_readmit, 0);

    // Turn 2 on the preempted-and-readmitted conversation (with `<think>\n\n</think>\n\n` stripped
    // from Turn 1's assistant turn) must reuse `preempted_anchor` cleanly.
    let turn2 = qwen.prepare(json!({
        "messages": [
            {"role": "user", "content": payload_of_bytes(preempted_seed, 180)},
            {"role": "assistant", "content": "Completed reply"},
            {"role": "user", "content": payload_of_bytes(2, 180)}
        ],
        "chat_template_kwargs": { "enable_thinking": false },
        "max_tokens": 4,
    }));
    assert!(turn2.prompt.preserve_message_anchor);
    let h_turn2 = scheduler.admit(spec_from_prepared(&turn2, 4, true)).unwrap();
    let (reused_turn2, _) = run_request_to_finish(&mut scheduler, h_turn2, &mut next_fence, 67, 4);
    assert_eq!(
        reused_turn2, preempted_anchor as u64,
        "Turn 2 after KV saturation and preemption readmission must reuse preserved anchor {preempted_anchor}"
    );
}
