/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#![cfg(all(feature = "server", feature = "runtime-core"))]

#[path = "support/native_prefix.rs"]
mod native_prefix;

use flare_helios::{frontend, model, scheduler};
#[path = "support/frontend.rs"]
mod support;

use flare_helios::{
    frontend::{
        Asset, Frontend, FrontendAssets, FrontendSettings, PromptEncoder, TokenizerSettings,
    },
    grammar::GrammarCompiler,
    output::tagged::OutputStart,
    server::{PreparedRequest, prepare_request},
};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::sync::atomic::{AtomicU64, Ordering};
use tokenizers::{AddedToken, Tokenizer};

static FIXTURE_ID: AtomicU64 = AtomicU64::new(0);

struct Fixture {
    frontend: Frontend,
    compiler: GrammarCompiler,
    config: model::ModelConfig,
}

fn tokenizer_asset() -> Asset {
    let mut alphabet: Vec<_> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .collect();
    alphabet.sort_unstable();
    let model = tokenizers::models::bpe::BPE::builder()
        .vocab_and_merges(
            alphabet
                .into_iter()
                .enumerate()
                .map(|(id, c)| (c.to_string(), id as u32))
                .collect::<tokenizers::models::bpe::Vocab>(),
            vec![],
        )
        .build()
        .unwrap();
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(
        tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, true, false),
    ));
    tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
    tokenizer
        .add_special_tokens(
            [
                "<｜begin▁of▁sentence｜>",
                "<｜end▁of▁sentence｜>",
                "<｜System｜>",
                "<｜User｜>",
                "<｜Assistant｜>",
                "<think>",
                "</think>",
                "<｜deepseek_image｜>",
            ]
            .map(|s| AddedToken::from(s, true)),
        )
        .unwrap();
    tokenizer.add_tokens([AddedToken::from("｜DSML｜", false)]).unwrap();
    let bytes = tokenizer.to_string(false).unwrap();
    let path = std::env::temp_dir().join(format!(
        "flare-deepseek-request-{}-{}.json",
        std::process::id(),
        FIXTURE_ID.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&path, &bytes).unwrap();
    Asset {
        path,
        sha256: format!("{:x}", Sha256::digest(bytes.as_bytes())),
        range: None,
    }
}

impl Fixture {
    fn new(encoder: PromptEncoder) -> Self {
        Self::with_defaults(encoder, json!({}))
    }

    fn with_defaults(encoder: PromptEncoder, defaults: Value) -> Self {
        let asset = tokenizer_asset();
        let template = (encoder == PromptEncoder::Jinja).then(|| {
            let text = "{% mark %}{{ messages | tojson }}\n{{ tools | default([]) | tojson }}\n{{ tool_choice | default('auto') }}";
            let path = asset.path.with_extension("jinja");
            std::fs::write(&path, text).unwrap();
            Asset { path, range: None, sha256: format!("{:x}", Sha256::digest(text.as_bytes())) }
        });
        let template_path = template.as_ref().map(|asset| asset.path.clone());
        let settings: FrontendSettings = serde_json::from_value(json!({
            "prompt_encoder": i32::from(encoder), "tokenizer": {}, "eos_token_ids": [257],
            "image_placeholder_token_id":Tokenizer::from_file(&asset.path).unwrap().token_to_id("<｜deepseek_image｜>").unwrap()
        }))
        .unwrap();
        let frontend = Frontend::load_with_settings(
            FrontendAssets {
                tokenizer: Asset {
                    path: asset.path.clone(),
                    sha256: asset.sha256.clone(),
                    range: asset.range,
                },
                tokens: TokenizerSettings::default(),
                chat_template: template,
            },
            defaults.as_object().unwrap().clone(),
            &settings,
        )
        .unwrap();
        std::fs::remove_file(asset.path).unwrap();
        if let Some(path) = template_path {
            std::fs::remove_file(path).unwrap();
        }
        let mut config =
            support::model_config(support::contract(if encoder == PromptEncoder::DeepseekV4 {
                "deepseek4"
            } else {
                "deepseek41"
            }));
        config.eos_token_ids = vec![
            frontend
                .tokenizer()
                .token_to_id("<｜end▁of▁sentence｜>")
                .unwrap(),
        ];
        let compiler = GrammarCompiler::new(
            frontend.tokenizer(),
            config.contract.vocabulary,
            &config.eos_token_ids,
            &flare_helios::model::reasoning_delimiter_tokens(&frontend, &config.contract.frontend)
                .unwrap(),
        )
        .unwrap();
        Self {
            frontend,
            compiler,
            config,
        }
    }

    fn prepare(&self, extra: Value) -> flare_helios::Result<PreparedRequest> {
        let mut body = json!({"model": self.config.model_id,
            "messages": [{"role":"system","content":"Policy"},{"role":"user","content":"Hello"}]});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        prepare_request(&self.frontend, None, &self.compiler, &self.config, body)
    }

    fn accepts(&self, extra: Value, text: &str) -> bool {
        let mut request = self.prepare(extra).unwrap();
        let mut grammar = request.prompt.grammar.take().unwrap();
        self.frontend
            .encode(text, false)
            .unwrap()
            .into_iter()
            .chain(self.config.eos_token_ids.iter().copied())
            .all(|token| grammar.advance(token).is_ok())
    }
}

fn boundary_effort_options(encoder: PromptEncoder) -> Vec<Value> {
    let mut options = vec![json!({})];
    if encoder == PromptEncoder::DeepseekV41 {
        options.push(json!({"reasoning_effort":80}));
    }
    options
}

#[test]
fn named_selection_only_filters_tools_and_none_restores_a_text_turn() {
    for encoder in [PromptEncoder::Jinja, PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
        let fixture = Fixture::new(encoder);
        let tools = json!([
            {"type":"function","function":{"name":"lookup","description":"Find a value",
                "parameters":{"type":"object","properties":{"query":{"type":"string"}}}}},
            {"type":"function","function":{"name":"other","description":"Another tool",
                "parameters":{"type":"object"}}}
        ]);
        let messages = json!([
            {"role":"system","content":"Policy"},
            {"role":"user","content":"Find a value"},
            {"role":"assistant","tool_calls":[{"id":"prior","type":"function","function":{"name":"other","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"prior","content":"Previous result"},
            {"role":"user","content":"Now look it up"}
        ]);
        let named = fixture.prepare(json!({"messages":messages,"tools":tools,
            "tool_choice":{"type":"function","function":{"name":"lookup"}}})).unwrap();
        let selected = fixture.prepare(json!({"messages":messages,"tools":[tools[0]],
            "tool_choice":"auto"})).unwrap();
        assert_eq!(named.rendered_prompt, selected.rendered_prompt, "{encoder:?}");
        assert_eq!(named.prompt.tokens, selected.prompt.tokens);
        assert_eq!(
            named.prompt.grammar.is_some(),
            encoder != PromptEncoder::Jinja,
            "{encoder:?}: named selection grammar presence"
        );
        assert!(named.rendered_prompt.contains("Previous result"));
        assert_eq!(named.output.content.tools.len(), 1);
        assert_eq!(named.output.content.tools[0]["function"]["name"], "lookup");

        let followup = json!([
            {"role":"user","content":"Find a value"},
            {"role":"assistant","tool_calls":[{"id":"chosen","type":"function","function":{"name":"lookup","arguments":"{\"query\":\"x\"}"}}]},
            {"role":"tool","tool_call_id":"chosen","content":"42"}
        ]);
        let none = fixture.prepare(json!({"messages":followup,"tools":tools,"tool_choice":"none"})).unwrap();
        let empty = fixture.prepare(json!({"messages":followup,"tools":[],"tool_choice":"none"})).unwrap();
        assert_eq!(none.rendered_prompt, empty.rendered_prompt);
        assert!(none.output.content.tools.is_empty());
        assert!(none.prompt.grammar.is_none());
    }
}

#[test]
fn native_encoders_checkpoint_each_message_prefix() {
    for encoder in [PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
        let fixture = Fixture::new(encoder);
        let messages = json!([
            {"role":"system","content":"Policy"},
            {"role":"assistant","content":"Opening reply"},
            {"role":"user","content":"Question"},
            {"role":"assistant","reasoning_content":"Thought", "content":"Answer"},
            {"role":"user","content":"Follow-up"}
        ]);
        for options in boundary_effort_options(encoder) {
            let prepared = fixture.prepare(json!({"messages":messages,"chat_template_kwargs":options})).unwrap();
            for count in 1..=messages.as_array().unwrap().len() {
                let prefix = native_prefix::without_generation(&fixture.frontend,
                    &messages.as_array().unwrap()[..count], options.as_object().unwrap());
                assert!(prepared.prompt.tokens.starts_with(&prefix.token_ids));
                assert!(prepared.prompt.message_boundaries.contains(&prefix.token_ids.len()),
                    "{encoder:?}, options {options}, message {count}");
            }
        }
    }
}

#[test]
fn native_boundaries_follow_merged_users_and_sorted_tool_results() {
    for encoder in [PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
        let fixture = Fixture::new(encoder);
        let messages = json!([
            {"role":"system","content":"Policy"},
            {"role":"user","content":"First user"},
            {"role":"user","content":"Second user"},
            {"role":"assistant","content":"","tool_calls":[
                {"id":"a","type":"function","function":{"name":"lookup","arguments":"{}"}},
                {"id":"b","type":"function","function":{"name":"lookup","arguments":"{}"}}
            ]},
            {"role":"tool","tool_call_id":"b","content":"Result B"},
            {"role":"tool","tool_call_id":"a","content":"Result A"}
        ]);
        for options in boundary_effort_options(encoder) {
            let prepared = fixture.prepare(json!({"messages":messages,"chat_template_kwargs":options})).unwrap();
            let text = &prepared.rendered_prompt;
            assert!(text.contains("First user\n\nSecond user"));
            assert!(text.find("Result A").unwrap() < text.find("Result B").unwrap());
            let token_end = |suffix: &str| {
                let byte = text.find(suffix).unwrap() + suffix.len();
                fixture.frontend.encode(&text[..byte], false).unwrap().len()
            };
            assert!(!prepared.prompt.message_boundaries.contains(&token_end("First user")));
            for suffix in ["Policy", "Second user", "Result A</tool_result>", "Result B</tool_result>"] {
                assert!(prepared.prompt.message_boundaries.contains(&token_end(suffix)),
                    "{encoder:?}, options {options}: {suffix}");
            }
        }
    }
}

#[test]
fn typed_native_settings_do_not_require_jinja_and_legacy_settings_do() {
    for encoder in [PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
        let fixture = Fixture::new(encoder);
        assert_eq!(fixture.frontend.prompt_encoder(), encoder);
        let request = fixture.prepare(json!({})).unwrap();
        assert_eq!(request.output.content.start, OutputStart::Reasoning);
        assert!(request.rendered_prompt.ends_with("<｜Assistant｜><think>"));
        let boundary = *request.prompt.message_boundaries.first().unwrap();
        assert!(boundary > 0 && boundary < request.prompt.tokens.len());
    }
    let asset = tokenizer_asset();
    let settings: FrontendSettings =
        serde_json::from_value(json!({"tokenizer":{},"eos_token_ids":[257]})).unwrap();
    assert_eq!(settings.prompt_encoder, PromptEncoder::Jinja);
    let assets = FrontendAssets {
        tokenizer: Asset {
            path: asset.path.clone(),
            sha256: asset.sha256.clone(),
            range: asset.range,
        },
        tokens: TokenizerSettings::default(),
        chat_template: None,
    };
    assert!(Frontend::load_with_settings(assets, Map::new(), &settings).is_err());
    std::fs::remove_file(asset.path).unwrap();
    assert!(
        serde_json::from_value::<FrontendSettings>(
            json!({"prompt_encoder":-1,"tokenizer":{},"eos_token_ids":[257]})
        )
        .is_err()
    );
}

#[test]
fn json_object_uses_the_official_prompt_and_schema_instructions_remain_explicit() {
    for encoder in [PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
        let f = Fixture::new(encoder);
        let object = json!({"enable_thinking":false,"response_format":{"type":"json_object"}});
        let actual = f.prepare(object.clone()).unwrap();
        let expected = f
            .frontend
            .render_chat(
                &[
                    json!({"role":"system","content":"Policy"}),
                    json!({"role":"user","content":"Hello"}),
                ],
                json!({"enable_thinking":false,"response_format":"json_object"})
                    .as_object()
                    .unwrap(),
            )
            .unwrap();
        assert_eq!(actual.rendered_prompt, expected.text);
        assert_eq!(actual.prompt.tokens, expected.token_ids);
        assert_eq!(actual.output.content.start, OutputStart::Content);
        assert!(actual.prompt.grammar.is_some());
        assert!(f.accepts(object.clone(), "{\"ok\":true}"));
        assert!(!f.accepts(object, "[1]"));
        let schema = json!({"enable_thinking":false,"response_format":{"type":"json_schema","json_schema":{
            "name":"answer","strict":true,"schema":{"type":"object","properties":{"ok":{"const":true}},"required":["ok"],"additionalProperties":false}
        }}});
        let request = f.prepare(schema.clone()).unwrap();
        assert!(request.rendered_prompt.contains("JSON schema:"));
        assert!(f.accepts(schema.clone(), "{\"ok\":true}"));
        assert!(!f.accepts(schema, "{\"ok\":false}"));
    }
}

#[test]
fn required_tools_in_chat_mode_start_inside_the_dsml_envelope() {
    for encoder in [PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
        let f = Fixture::new(encoder);
        let options = json!({"enable_thinking":false,"tool_choice":"required",
            "tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}],
            "response_format":{"type":"json_object"}});
        let request = f.prepare(options.clone()).unwrap();
        assert_eq!(
            request.output.content.start,
            OutputStart::ToolBody,
            "{}",
            request.rendered_prompt
        );
        let (open, invoke, close) = if encoder == PromptEncoder::DeepseekV4 {
            (
                "<｜DSML｜tool_calls>",
                "<｜DSML｜invoke name=\"lookup\"></｜DSML｜invoke>",
                "</｜DSML｜tool_calls>",
            )
        } else {
            (
                "<｜DSML｜ calls>",
                "<｜DSML｜ invoke name=\"lookup\"></｜DSML｜ invoke>",
                "</｜DSML｜ calls>",
            )
        };
        assert!(request.rendered_prompt.trim_end().ends_with(open));
        assert!(request.prompt.grammar.is_some());
        assert!(!f.accepts(options.clone(), "{\"ok\":true}"));
        let completion = format!("{invoke}\n{close}{{\"ok\":true}}");
        assert!(f.accepts(options.clone(), &completion));
        assert!(!f.accepts(options.clone(), &format!("{invoke}{{\"ok\":true}}")));
        let mut automatic = options.clone();
        automatic["tool_choice"] = json!("auto");
        assert!(f.accepts(automatic, &format!("{open}{invoke}{close}{{\"ok\":true}}")));
        let mut output = flare_helios::output::OutputPipeline::new(request.output);
        let mut events = Vec::new();
        let mut decoder = f.frontend.incremental_decoder(false);
        for token in f.frontend.encode(&completion, false).unwrap() {
            events.extend(output.push(flare_helios::output::Input::Token(token)).unwrap());
            if let Some(text) = decoder.push(&[token]).unwrap() {
                events.extend(output.push(flare_helios::output::Input::Text(&text)).unwrap());
            }
        }
        let remaining = decoder.finish().unwrap();
        if !remaining.is_empty() {
            events.extend(output.push(flare_helios::output::Input::Text(&remaining)).unwrap());
        }
        events.extend(
            output
                .finish(flare_helios::output::Termination::Eos)
                .unwrap(),
        );
        assert!(events.iter().any(|event| matches!(event,
            flare_helios::output::Event::ToolBegin { name, .. } if name == "lookup")));
        assert!(
            events.contains(&flare_helios::output::Event::ToolArguments {
                index: 0,
                text: "{}".into()
            })
        );
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, flare_helios::output::Event::Content(_)))
        );
    }
}

#[test]
fn native_reasoning_options_are_validated_through_request_preparation() {
    for encoder in [PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
        let f = Fixture::new(encoder);
        for effort in ["low", "high", "xhigh", "max"] {
            assert!(f.prepare(json!({"reasoning_effort":effort})).is_ok());
        }
        for extra in [
            json!({"chat_template_kwargs":{"reasoning_effort":101}}),
            json!({"chat_template_kwargs":{"drop_thinking":true}}),
            json!({"chat_template_kwargs":{"continue_final_message":true}}),
            json!({"chat_template_kwargs":{"add_generation_prompt":"false"}}),
            json!({
                "messages": [
                    {"role":"user","content":"Hello"},
                    {"role":"assistant","content":"Partial"}
                ],
                "continue_final_message": true,
                "add_generation_prompt": true
            }),
        ] {
            assert!(f.prepare(extra.clone()).is_err(), "{extra}");
        }
        let no_gen = f
            .prepare(json!({"chat_template_kwargs":{"add_generation_prompt":false}}))
            .unwrap();
        assert!(!no_gen.rendered_prompt.contains("<｜Assistant｜>"));
        assert_eq!(no_gen.output.content.start, OutputStart::Content);
    }
}

fn assert_request_effort(fixture: &Fixture, request: &PreparedRequest, score: u8) {
    assert!(request.rendered_prompt.contains(&format!("Reasoning Effort: {score} (range 1-100")));
    assert_eq!(request.rendered_prompt.matches("Reasoning Effort:").count(), 1);
    assert_eq!(request.prompt.tokens,
        fixture.frontend.encode(&request.rendered_prompt, false).unwrap());
    assert_eq!(request.output.content.start, OutputStart::Reasoning);
}

#[test]
fn numeric_scores_reach_the_encoded_prompt_through_both_chat_option_paths() {
    let fixture = Fixture::new(PromptEncoder::DeepseekV41);
    for score in [1u8, 80, 100] {
        let direct = fixture.prepare(json!({"reasoning_effort":score})).unwrap();
        let kwargs = fixture.prepare(json!({"chat_template_kwargs":{"reasoning_effort":score}})).unwrap();
        assert_request_effort(&fixture, &direct, score);
        assert_eq!(direct.rendered_prompt, kwargs.rendered_prompt);
        assert_eq!(direct.prompt.tokens, kwargs.prompt.tokens);
    }
    let eighty = fixture.prepare(json!({"reasoning_effort":80})).unwrap();
    let high = fixture.prepare(json!({"reasoning_effort":"high"})).unwrap();
    assert_ne!(eighty.prompt.tokens, high.prompt.tokens);
    let nested_override = fixture.prepare(json!({"reasoning_effort":50,
        "chat_template_kwargs":{"reasoning_effort":80}})).unwrap();
    assert_eq!(nested_override.rendered_prompt, eighty.rendered_prompt);
    assert_eq!(nested_override.prompt.tokens, eighty.prompt.tokens);
    for (name, score) in [("low", 50), ("high", 75), ("xhigh", 75), ("max", 100)] {
        let named = fixture.prepare(json!({"reasoning_effort":name})).unwrap();
        let numeric = fixture.prepare(json!({"reasoning_effort":score})).unwrap();
        assert_eq!(numeric.rendered_prompt, named.rendered_prompt, "{name}");
        assert_eq!(numeric.prompt.tokens, named.prompt.tokens);
    }
}

#[test]
fn invalid_scores_and_v4_numeric_requests_fail_before_admission() {
    let invalid = [json!(0), json!(101), json!(-1), json!(80.0), json!(80.5),
        json!(true), json!(false), json!("80"), json!(u64::MAX),
        serde_json::from_str::<Value>("18446744073709551616").unwrap()];
    for encoder in [PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
        let fixture = Fixture::new(encoder);
        for score in &invalid {
            for extra in [json!({"reasoning_effort":score}),
                          json!({"chat_template_kwargs":{"reasoning_effort":score}})] {
                assert!(fixture.prepare(extra.clone()).is_err(), "{encoder:?}: {extra}");
            }
        }
    }
    let v4 = Fixture::new(PromptEncoder::DeepseekV4);
    for score in [1, 80, 100] {
        assert!(v4.prepare(json!({"reasoning_effort":score})).is_err());
        assert!(v4.prepare(json!({"chat_template_kwargs":{"reasoning_effort":score}})).is_err());
    }
}

#[test]
fn numeric_defaults_null_and_named_requests_preserve_request_isolation() {
    let fixture = Fixture::with_defaults(PromptEncoder::DeepseekV41, json!({"reasoning_effort":80}));
    for (extra, score) in [
        (json!({}), 80),
        (json!({"reasoning_effort":1}), 1),
        (json!({"chat_template_kwargs":{"reasoning_effort":"low"}}), 50),
        (json!({"reasoning_effort":null}), 75),
        (json!({"chat_template_kwargs":{"reasoning_effort":null}}), 75),
        (json!({}), 80),
    ] {
        assert_request_effort(&fixture, &fixture.prepare(extra).unwrap(), score);
    }
    let named = Fixture::with_defaults(PromptEncoder::DeepseekV41, json!({"reasoning_effort":"low"}));
    assert_request_effort(&named, &named.prepare(json!({})).unwrap(), 50);
    let off = fixture.prepare(json!({"reasoning_effort":80,"enable_thinking":false})).unwrap();
    assert!(!off.rendered_prompt.contains("Reasoning Effort:"));
    assert!(off.rendered_prompt.ends_with("</think>"));
    assert_eq!(off.output.content.start, OutputStart::Content);
    assert_request_effort(&fixture, &fixture.prepare(json!({})).unwrap(), 80);
}

#[test]
fn base64_images_follow_the_rendered_placeholder_order() {
    use base64::Engine;
    use flare_helios::frontend::images::{
        DeepseekRowMajorImageSettings, ImageLimits, ImageProcessor, ImageSettings,
    };
    use flare_helios::model::contract::{
        ImageLayoutKind, ImagePreparationKind, ImageSpan, ImageTokenLayout,
    };

    fn encoded_image(rgb: [u8; 3]) -> (Vec<u8>, String) {
        let mut bytes = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut bytes, 1, 1);
            encoder.set_color(png::ColorType::Rgb);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header().unwrap();
            writer.write_image_data(&rgb).unwrap();
        }
        let url = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&bytes)
        );
        (bytes, url)
    }
    for encoder in [PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
        let mut f = Fixture::new(encoder);
        let settings = if encoder == PromptEncoder::DeepseekV41 {
            // This support fixture is text-only; declare the recipe's row-major image inputs locally.
            let image_start = f.config.contract.vocabulary as u32;
            f.config.contract.input_vocabulary = f.config.contract.vocabulary + 4;
            f.config.contract.vision = model::VisionCapabilities {
                feature_slots: 4,
                features_per_request: 4096,
                max_images: 4,
                patches_per_feature: 9,
                patch_capacities: vec![576, 1152, 2304, 4608, 9216],
                patch_features: 0,
            };
            let syntax = &mut f.config.contract.frontend;
            syntax.image_preparation = Some(ImagePreparationKind::DeepseekRowMajor);
            syntax.image_layout = Some(ImageLayoutKind::DeepseekRowMajor);
            syntax.rejected_tokens.clear();
            syntax.image_tokens = Some(ImageTokenLayout {
                feature_token: image_start + 1,
                video_feature_token: None,
                span: Some(ImageSpan {
                    start_token: image_start,
                    end_token: image_start + 3,
                    max_tokens: 1024,
                    interior_tokens: vec![image_start + 2],
                    unscoped_tokens: vec![],
                }),
            });
            ImageSettings::DeepseekRowMajor(DeepseekRowMajorImageSettings {
                min_pixels: 46656,
                max_tokens: 1024,
                max_width_height_ratio: None,
            })
        } else {
            ImageSettings::Deepseek4 {}
        };
        let processor = ImageProcessor::load(settings, ImageLimits::default()).unwrap();
        for options in boundary_effort_options(encoder) {
            let (red, red_url) = encoded_image([255, 0, 0]);
            let (green, green_url) = encoded_image([0, 255, 0]);
            let messages = json!([{"role":"user","content":[
                {"type":"image_url","image_url":{"url":green_url}},
                {"type":"text","text":"First"},
                {"type":"image_url","image_url":{"url":red_url}},
                {"type":"text","text":"Second"}
            ]}]);
            let rendered = f
                .frontend
                .render_chat(messages.as_array().unwrap(), options.as_object().unwrap())
                .unwrap();
            assert_eq!(rendered.image_sources, vec![green_url, red_url]);
            let request = prepare_request(
                &f.frontend,
                Some(&processor),
                &f.compiler,
                &f.config,
                json!({"model":f.config.model_id,"messages":messages,"chat_template_kwargs":options}),
            )
            .unwrap();
            let expected = processor
                .process(&[
                    processor.decode_png(&green).unwrap(),
                    processor.decode_png(&red).unwrap(),
                ])
                .unwrap();
            let mut actual = flare_helios::frontend::images::ProcessedImages::default();
            for image in &request.prompt.conditioned_inputs {
                actual.append(image.materialize().unwrap());
            }
            assert_eq!(actual.pixel_values, expected.pixel_values);
            assert_eq!(actual.geometry.len(), 2);
            assert_eq!(request.rendered_prompt, rendered.text);
            if encoder == PromptEncoder::DeepseekV41 {
                let score = options["reasoning_effort"].as_u64().unwrap_or(75);
                assert!(request.rendered_prompt.contains(&format!("Reasoning Effort: {score} (range 1-100")));
            }
            let complete_message = native_prefix::without_generation(&f.frontend, messages.as_array().unwrap(), options.as_object().unwrap());
            let complete_message = flare_helios::model::prepare_input(&f.config, &f.frontend,
                Some(&processor), &complete_message,
                vec![processor.decode_png(&green).unwrap(), processor.decode_png(&red).unwrap()]).unwrap();
            assert!(request.prompt.tokens.starts_with(&complete_message.tokens));
            assert!(request.prompt.message_boundaries.contains(&complete_message.tokens.len()));
        }
    }
}

#[test]
fn decision_generation_prompt_prepares_a_nonthinking_first_assistant_token() {
    for encoder in [PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
        let mut fixture = Fixture::new(encoder);
        fixture.config.max_top_logprobs = 1;
        let prepared = fixture
            .prepare(json!({
                "messages":[
                    {"role":"system","content":"Select one label."},
                    {"role":"user","content":"State: charged twice"},
                    {"role":"assistant","content":"State received."},
                    {"role":"user","content":"Question: refund? A: false B: true\nAnswer:"}
                ],
                "chat_template_kwargs":{"enable_thinking":false,"add_generation_prompt":true},
                "max_tokens":1,"ignore_eos":true,"logprobs":true
            }))
            .unwrap();
        assert!(prepared.rendered_prompt.contains("Answer:"));
        assert!(prepared.rendered_prompt.ends_with("</think>"));
        assert_eq!(
            prepared.prompt.tokens,
            fixture
                .frontend
                .encode(&prepared.rendered_prompt, false)
                .unwrap()
        );
        assert_eq!(prepared.output.content.start, OutputStart::Content);
    }
}

#[test]
fn added_non_special_dsml_token_produces_tool_calls() {
    for encoder in [PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
        let f = Fixture::new(encoder);
        let token = f.frontend.tokenizer().token_to_id("｜DSML｜").unwrap();
        assert!(!f.frontend.tokenizer().get_added_vocabulary().is_special_token("｜DSML｜"));
        let request = f.prepare(json!({"tools":[{"type":"function","function":{
            "name":"get_weather","parameters":{"type":"object"}
        }}]})).unwrap();
        assert!(request.output.control_tokens.contains(&(token, "｜DSML｜".to_owned())));
        let (block, invoke, parameter) = if encoder == PromptEncoder::DeepseekV4 {
            ("tool_calls", "invoke", "parameter")
        } else {
            (" calls", " invoke", " parameter")
        };
        let completion = format!("</think>I'll check.\n\n<｜DSML｜{block}>\n<｜DSML｜{invoke} name=\"get_weather\">\n<｜DSML｜{parameter} name=\"location\" string=\"true\">Berlin</｜DSML｜{parameter}>\n</｜DSML｜{invoke}>\n</｜DSML｜{block}>");
        let mut output = flare_helios::output::OutputPipeline::new(request.output);
        let mut decoder = f.frontend.incremental_decoder(false);
        let mut events = Vec::new();
        for id in f.frontend.encode(&completion, false).unwrap() {
            events.extend(output.push(flare_helios::output::Input::Token(id)).unwrap());
            if let Some(text) = decoder.push(&[id]).unwrap() {
                events.extend(output.push(flare_helios::output::Input::Text(&text)).unwrap());
            }
        }
        let rest = decoder.finish().unwrap();
        if !rest.is_empty() {
            events.extend(output.push(flare_helios::output::Input::Text(&rest)).unwrap());
        }
        events.extend(output.finish(flare_helios::output::Termination::Eos).unwrap());
        assert!(events.iter().any(|event| matches!(event,
            flare_helios::output::Event::ToolBegin { name, .. } if name == "get_weather")));
        let arguments: String = events
            .iter()
            .filter_map(|event| match event {
                flare_helios::output::Event::ToolArguments { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            serde_json::from_str::<Value>(&arguments).unwrap(),
            json!({"location": "Berlin"})
        );
        assert!(events.iter().any(|event| matches!(event, flare_helios::output::Event::ToolEnd { .. })));
    }
}

#[test]
fn required_and_named_tools_keep_the_thinking_prompt() {
    for encoder in [PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
        let fixture = Fixture::new(encoder);
        let tools = json!([
            {"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}},
            {"type":"function","function":{"name":"other","parameters":{"type":"object"}}}
        ]);
        for thinking in [json!({}), json!({"enable_thinking":true}), json!({"thinking_mode":"thinking"})] {
            let required = fixture.prepare(json!({"tools":tools,"tool_choice":"required", "chat_template_kwargs":thinking})).unwrap();
            let automatic = fixture.prepare(json!({"tools":tools,"tool_choice":"auto", "chat_template_kwargs":thinking})).unwrap();
            assert_eq!(required.rendered_prompt, automatic.rendered_prompt, "{encoder:?} {thinking}");
            assert_eq!(required.prompt.tokens, automatic.prompt.tokens);
            assert_eq!(required.output.content.start, OutputStart::Reasoning);
            assert!(required.rendered_prompt.ends_with("<｜Assistant｜><think>"));
            let named = fixture.prepare(json!({"tools":tools,"tool_choice":{"type":"function","function":{"name":"lookup"}},"chat_template_kwargs":thinking})).unwrap();
            assert_eq!(named.output.content.start, OutputStart::Reasoning);
            assert_eq!(named.output.content.tools.len(), 1);
            assert_eq!(named.output.content.tools[0]["function"]["name"], "lookup");
        }
        assert!(fixture.prepare(json!({"tool_choice":"required","tools":[]})).is_err());
    }
}

#[test]
fn non_strict_deepseek_required_and_named_tool_choice_compile_dsml_grammars() {
    for encoder in [PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
        let f = Fixture::new(encoder);
        let (block, invoke, parameter) = if encoder == PromptEncoder::DeepseekV4 {
            ("tool_calls", "invoke", "parameter")
        } else {
            (" calls", " invoke", " parameter")
        };
        let tools = json!([
            {"type":"function","function":{"name":"calculator",
                "parameters":{"type":"object","properties":{"expression":{"type":"string"}}}}},
            {"type":"function","function":{"name":"other",
                "parameters":{"type":"object","properties":{"expression":{"type":"string"}}}}}
        ]);
        let call = |name: &str, value: &str| format!(
            "<｜DSML｜{block}><｜DSML｜{invoke} name=\"{name}\"><｜DSML｜{parameter} name=\"expression\" string=\"true\">{value}</｜DSML｜{parameter}></｜DSML｜{invoke}></｜DSML｜{block}>"
        );
        let calculator_call = call("calculator", "7 * 8");
        let other_call = call("other", "3 + 4");
        let undeclared_call = call("undeclared_helper", "1");
        let two_invokes = format!(
            "<｜DSML｜{block}><｜DSML｜{invoke} name=\"calculator\"><｜DSML｜{parameter} name=\"expression\" string=\"true\">1</｜DSML｜{parameter}></｜DSML｜{invoke}><｜DSML｜{invoke} name=\"other\"><｜DSML｜{parameter} name=\"expression\" string=\"true\">2</｜DSML｜{parameter}></｜DSML｜{invoke}></｜DSML｜{block}>"
        );

        for thinking in [
            json!({}),
            json!({"chat_template_kwargs":{"enable_thinking":true}}),
            json!({"chat_template_kwargs":{"thinking_mode":"thinking"}}),
        ] {
            let with_thinking = |base: Value| -> Value {
                let mut object = base.as_object().unwrap().clone();
                object.extend(thinking.as_object().unwrap().clone());
                Value::Object(object)
            };
            let automatic_opts = with_thinking(json!({"tools": tools, "tool_choice": "auto"}));
            let required_opts = with_thinking(json!({"tools": tools, "tool_choice": "required"}));
            let automatic = f.prepare(automatic_opts).unwrap();
            let required = f.prepare(required_opts.clone()).unwrap();
            assert_eq!(required.rendered_prompt, automatic.rendered_prompt, "{encoder:?} {thinking}");
            assert_eq!(required.prompt.tokens, automatic.prompt.tokens, "{encoder:?} {thinking}");
            assert_eq!(required.output.content.start, OutputStart::Reasoning);
            assert!(required.prompt.grammar.is_some(), "{encoder:?} {thinking}");
            assert!(
                required.output.content.tools.iter().all(|tool| {
                    tool["function"]["strict"].as_bool() != Some(true)
                }),
                "{encoder:?} {thinking}: non-strict tools were promoted to strict buffering"
            );

            let prefix = "Thinking.</think>";
            assert!(f.accepts(required_opts.clone(), &format!("{prefix}{calculator_call}")));
            assert!(f.accepts(required_opts.clone(), &format!("{prefix}\n\n{calculator_call}")));
            assert!(!f.accepts(required_opts.clone(), &format!("{prefix}7 times 8 is 56.")));
            assert!(!f.accepts(
                required_opts.clone(),
                &format!("{prefix}7 times 8 is 56.\n\n{calculator_call}")
            ));
            assert!(!f.accepts(required_opts.clone(), &format!("{prefix}{undeclared_call}")));
            assert!(
                f.accepts(required_opts.clone(), &format!("{prefix}{two_invokes}")),
                "{encoder:?} {thinking}: parallel calls must remain allowed by default"
            );

            let single_opts = with_thinking(json!({
                "tools": tools,
                "tool_choice": "required",
                "parallel_tool_calls": false
            }));
            assert!(f.accepts(single_opts.clone(), &format!("{prefix}{calculator_call}")));
            assert!(
                !f.accepts(single_opts, &format!("{prefix}{two_invokes}")),
                "{encoder:?} {thinking}: parallel_tool_calls=false accepted two invokes"
            );

            let named_opts = with_thinking(json!({
                "tools": tools,
                "tool_choice": {"type":"function","function":{"name":"calculator"}}
            }));
            let named = f.prepare(named_opts.clone()).unwrap();
            let single_auto = f.prepare(with_thinking(json!({
                "tools": [tools[0].clone()],
                "tool_choice": "auto"
            }))).unwrap();
            assert!(named.prompt.grammar.is_some(), "{encoder:?} {thinking}");
            assert_eq!(named.rendered_prompt, single_auto.rendered_prompt, "{encoder:?} {thinking}");
            assert_eq!(named.prompt.tokens, single_auto.prompt.tokens, "{encoder:?} {thinking}");
            assert_eq!(named.output.content.tools.len(), 1);
            assert_eq!(named.output.content.tools[0]["function"]["name"], "calculator");
            assert!(f.accepts(named_opts.clone(), &format!("{prefix}{calculator_call}")));
            assert!(!f.accepts(named_opts.clone(), &format!("{prefix}{other_call}")));
            assert!(!f.accepts(
                named_opts.clone(),
                &format!("{prefix}7 times 8 is 56.\n\n{calculator_call}")
            ));
        }

        let chat = json!({"chat_template_kwargs":{"thinking_mode":"chat"}});
        let with_chat = |base: Value| -> Value {
            let mut object = base.as_object().unwrap().clone();
            object.extend(chat.as_object().unwrap().clone());
            Value::Object(object)
        };
        let chat_required_opts = with_chat(json!({"tools": tools, "tool_choice": "required"}));
        let chat_required = f.prepare(chat_required_opts).unwrap();
        assert_eq!(chat_required.output.content.start, OutputStart::ToolBody, "{encoder:?}");
        assert!(chat_required.prompt.grammar.is_none(), "{encoder:?}");

        let chat_named_opts = with_chat(json!({
            "tools": tools,
            "tool_choice": {"type":"function","function":{"name":"calculator"}}
        }));
        let chat_named = f.prepare(chat_named_opts.clone()).unwrap();
        assert!(chat_named.prompt.grammar.is_some(), "{encoder:?}");
        assert!(f.accepts(chat_named_opts.clone(), &calculator_call));
        assert!(!f.accepts(chat_named_opts.clone(), "7 times 8 is 56."));
        assert!(!f.accepts(
            chat_named_opts.clone(),
            &format!("7 times 8 is 56.\n\n{calculator_call}")
        ));

        for thinking in [
            json!({}),
            json!({"chat_template_kwargs":{"enable_thinking":true}}),
            json!({"chat_template_kwargs":{"thinking_mode":"thinking"}}),
            json!({"chat_template_kwargs":{"thinking_mode":"chat"}}),
        ] {
            let mut options = json!({
                "tools": [tools[0].clone()],
                "tool_choice": "auto"
            });
            options.as_object_mut().unwrap().extend(thinking.as_object().unwrap().clone());
            let automatic = f.prepare(options).unwrap();
            assert!(automatic.prompt.grammar.is_none(), "{encoder:?} {thinking}");
        }

        let stop_id = f.frontend.tokenizer().token_to_id("</think>").unwrap();
        for extra in [
            json!({"tools": tools, "tool_choice": "required", "ignore_eos": true}),
            json!({"tools": tools, "tool_choice": "required", "stop_token_ids": [stop_id]}),
        ] {
            let request = f.prepare(extra).unwrap();
            assert!(request.prompt.grammar.is_none(), "{encoder:?}");
        }
    }
}

#[test]
fn non_wire_identifier_tool_names_skip_dsml_required_and_named_grammar() {
    for encoder in [PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
        let f = Fixture::new(encoder);
        for name in [
            "weird\"name".to_owned(),
            "weird name".to_owned(),
            "weird<name>".to_owned(),
            "weird｜name".to_owned(),
            "a".repeat(257),
        ] {
            let tools = json!([
                {"type":"function","function":{"name": name, "parameters":{"type":"object"}}}
            ]);
            for tool_choice in [
                json!("required"),
                json!({"type":"function","function":{"name": name}}),
            ] {
                let request = f
                    .prepare(json!({"tools": tools, "tool_choice": tool_choice}))
                    .unwrap();
                assert!(
                    request.prompt.grammar.is_none(),
                    "{encoder:?} {name:?} {tool_choice}"
                );
            }
        }
    }
}

#[test]
fn non_strict_deepseek_required_and_named_tool_choice_keep_lark_grammar() {
    for encoder in [PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
        let f = Fixture::new(encoder);
        let tools = json!([
            {"type":"function","function":{"name":"calculator",
                "parameters":{"type":"object","properties":{"expression":{"type":"string"}}}}}
        ]);
        for tool_choice in [
            json!("required"),
            json!({"type":"function","function":{"name":"calculator"}}),
        ] {
            let options = json!({
                "tools": tools,
                "tool_choice": tool_choice,
                "grammar": "start: /yes/"
            });
            let request = f.prepare(options.clone()).unwrap();
            assert!(request.prompt.grammar.is_some(), "{encoder:?} {tool_choice}");
            assert!(
                f.accepts(options.clone(), "Thinking.</think>yes"),
                "{encoder:?} {tool_choice}"
            );
            assert!(
                !f.accepts(options.clone(), "Thinking.</think>maybe"),
                "{encoder:?} {tool_choice}"
            );
        }
    }
}

#[test]
fn non_strict_deepseek_required_and_named_tool_choice_validate_structured_output() {
    for encoder in [PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
        let f = Fixture::new(encoder);
        let (block, invoke, parameter) = if encoder == PromptEncoder::DeepseekV4 {
            ("tool_calls", "invoke", "parameter")
        } else {
            (" calls", " invoke", " parameter")
        };
        let tools = json!([
            {"type":"function","function":{"name":"calculator",
                "parameters":{"type":"object","properties":{"expression":{"type":"string"}}}}}
        ]);
        let call = format!(
            "<｜DSML｜{block}><｜DSML｜{invoke} name=\"calculator\"><｜DSML｜{parameter} name=\"expression\" string=\"true\">7 * 8</｜DSML｜{parameter}></｜DSML｜{invoke}></｜DSML｜{block}>"
        );
        let schema = json!({
            "type":"object",
            "properties":{"answer":{"type":"string"}},
            "required":["answer"],
            "additionalProperties":false
        });
        for tool_choice in [
            json!("required"),
            json!({"type":"function","function":{"name":"calculator"}}),
        ] {
            for response_format in [
                json!({"type":"json_object"}),
                json!({"type":"json_schema","json_schema":{
                    "name":"answer","strict":true,"schema":schema.clone()
                }}),
            ] {
                let options = json!({
                    "tools": tools,
                    "tool_choice": tool_choice,
                    "response_format": response_format
                });
                let request = f.prepare(options.clone()).unwrap();
                assert!(request.prompt.grammar.is_some(), "{encoder:?} {tool_choice}");
                assert!(
                    !f.accepts(options.clone(), "Thinking.</think>{\"answer\":\"42\"}"),
                    "{encoder:?} {tool_choice}: direct JSON answer must be rejected"
                );
                assert!(
                    f.accepts(options.clone(), &format!("Thinking.</think>{call}")),
                    "{encoder:?} {tool_choice}: declared DSML call must be accepted"
                );
            }
            for (invalid_schema, expected_error) in [
                (
                    json!({"type":"object","dependentRequired":{"answer":["answer"]}}),
                    "unsupported JSON-schema keyword",
                ),
                (
                    json!({
                        "type":"object",
                        "properties":{"answer":{"type":"string","format":"not-a-format"}},
                        "required":["answer"],
                        "additionalProperties":false
                    }),
                    "invalid grammar: Unknown format: not-a-format",
                ),
            ] {
                let options = json!({
                    "tools": tools,
                    "tool_choice": tool_choice,
                    "response_format":{"type":"json_schema","json_schema":{
                        "name":"answer","strict":true,"schema":invalid_schema
                    }}
                });
                let error = match f.prepare(options) {
                    Ok(_) => panic!("{encoder:?} {tool_choice}: invalid schema was admitted"),
                    Err(error) => error.to_string(),
                };
                assert!(
                    error.contains(expected_error),
                    "{encoder:?} {tool_choice}: unexpected error {error}"
                );
            }
        }
        let large_schema = json!({
            "type":"object",
            "properties":{"answer":{"type":"string"}},
            "required":["answer"],
            "additionalProperties":false,
            "description":"x".repeat(261_500)
        });
        for tool_choice in [
            json!("required"),
            json!({"type":"function","function":{"name":"calculator"}}),
        ] {
            let options = json!({
                "tools": tools,
                "tool_choice": tool_choice,
                "response_format":{"type":"json_schema","json_schema":{
                    "name":"answer","strict":true,"schema":large_schema.clone()
                }}
            });
            let request = f.prepare(options).unwrap();
            assert!(
                request.prompt.grammar.is_some(),
                "{encoder:?} {tool_choice}: large valid schema must compile"
            );
        }
    }
}

#[test]
fn strict_deepseek_required_and_named_tool_choice_reject_pre_tool_prose() {
    for encoder in [PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
        let f = Fixture::new(encoder);
        let (block, invoke, parameter) = if encoder == PromptEncoder::DeepseekV4 {
            ("tool_calls", "invoke", "parameter")
        } else {
            (" calls", " invoke", " parameter")
        };
        let call = format!(
            "<｜DSML｜{block}><｜DSML｜{invoke} name=\"calculator\"><｜DSML｜{parameter} name=\"expression\" string=\"true\">7 * 8</｜DSML｜{parameter}></｜DSML｜{invoke}></｜DSML｜{block}>"
        );
        let tools = json!([
            {"type":"function","function":{
                "name":"calculator",
                "strict":true,
                "parameters":{
                    "type":"object",
                    "properties":{"expression":{"type":"string"}},
                    "required":["expression"],
                    "additionalProperties":false
                }
            }},
            {"type":"function","function":{"name":"other",
                "parameters":{"type":"object","properties":{"expression":{"type":"string"}}}}}
        ]);
        let single = format!("Thinking.</think>{call}");
        let spaced = format!("Thinking.</think>\n\n{call}");
        let prose_prefix = format!("Thinking.</think>7 times 8 is 56.{call}");
        for tool_choice in [
            json!("required"),
            json!({"type":"function","function":{"name":"calculator"}}),
        ] {
            let options = json!({"tools": tools, "tool_choice": tool_choice});
            let request = f.prepare(options.clone()).unwrap();
            assert!(request.prompt.grammar.is_some(), "{encoder:?} {tool_choice}");
            assert!(!f.accepts(options.clone(), &prose_prefix), "{encoder:?} {tool_choice}");
            assert!(f.accepts(options.clone(), &single), "{encoder:?} {tool_choice}");
            assert!(f.accepts(options.clone(), &spaced), "{encoder:?} {tool_choice}");
        }
        let automatic = json!({"tools": tools, "tool_choice": "auto"});
        assert!(f.accepts(
            automatic,
            &format!("Thinking.</think>Checking weather.\n\n{call}")
        ), "{encoder:?}");
    }
}

#[test]
fn strict_function_tools_constrain_dsml_for_v4_and_v41_and_parse_end_to_end() {
    let weather_schema = json!({
        "type": "object",
        "properties": {
            "location": {"type": "string", "minLength": 2},
            "days": {"type": "integer", "minimum": 1, "maximum": 7},
            "meta": {
                "type": "object",
                "properties": {
                    "units": {"enum": ["celsius", "fahrenheit", "literal </｜DSML｜parameter>", "literal </｜DSML｜ parameter>"]}
                },
                "required": ["units"],
                "additionalProperties": false
            }
        },
        "required": ["location", "days", "meta"],
        "additionalProperties": false
    });

    for encoder in [PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
        let f = Fixture::new(encoder);
        let (block, invoke, parameter) = if encoder == PromptEncoder::DeepseekV4 {
            ("tool_calls", "invoke", "parameter")
        } else {
            (" calls", " invoke", " parameter")
        };

        let tools = json!([
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "strict": true,
                    "parameters": weather_schema
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "free_note",
                    "strict": false,
                    "parameters": {"type": "object"}
                }
            }
        ]);

        let auto_opts = json!({
            "tools": tools,
            "tool_choice": "auto"
        });
        let valid_call = format!(
            "<｜DSML｜{block}>\n<｜DSML｜{invoke} name=\"get_weather\">\n\
             <｜DSML｜{parameter} name=\"location\" string=\"true\">Berlin</｜DSML｜{parameter}>\n\
             <｜DSML｜{parameter} name=\"days\" string=\"false\">3</｜DSML｜{parameter}>\n\
             <｜DSML｜{parameter} name=\"meta\" string=\"false\">{{\"units\":\"celsius\"}}</｜DSML｜{parameter}>\n\
             </｜DSML｜{invoke}>\n</｜DSML｜{block}>"
        );

        // Auto allows plain prose, prose + strict call, non-strict tool, or undeclared tool
        assert!(f.accepts(auto_opts.clone(), "Thinking.</think>It is sunny today."));
        assert!(f.accepts(
            auto_opts.clone(),
            &format!("Thinking.</think>Checking weather.\n\n{valid_call}")
        ));
        assert!(f.accepts(
            auto_opts.clone(),
            &format!(
                "Thinking.</think><｜DSML｜{block}><｜DSML｜{invoke} name=\"free_note\"><｜DSML｜{parameter} name=\"any\" string=\"true\">ok</｜DSML｜{parameter}></｜DSML｜{invoke}></｜DSML｜{block}>"
            )
        ));
        assert!(f.accepts(
            auto_opts.clone(),
            &format!(
                "Thinking.</think><｜DSML｜{block}><｜DSML｜{invoke} name=\"undeclared_helper\"><｜DSML｜{parameter} name=\"x\" string=\"false\">1</｜DSML｜{parameter}></｜DSML｜{invoke}></｜DSML｜{block}>"
            )
        ));

        // Strict tool rejects wrong string="true"/"false" tag, missing required param, or extra param
        let bad_string_flag = format!(
            "Thinking.</think><｜DSML｜{block}><｜DSML｜{invoke} name=\"get_weather\">\
             <｜DSML｜{parameter} name=\"location\" string=\"true\">Berlin</｜DSML｜{parameter}>\
             <｜DSML｜{parameter} name=\"days\" string=\"true\">3</｜DSML｜{parameter}>\
             <｜DSML｜{parameter} name=\"meta\" string=\"false\">{{\"units\":\"celsius\"}}</｜DSML｜{parameter}>\
             </｜DSML｜{invoke}></｜DSML｜{block}>"
        );
        assert!(!f.accepts(auto_opts.clone(), &bad_string_flag));

        let missing_param = format!(
            "Thinking.</think><｜DSML｜{block}><｜DSML｜{invoke} name=\"get_weather\">\
             <｜DSML｜{parameter} name=\"location\" string=\"true\">Berlin</｜DSML｜{parameter}>\
             </｜DSML｜{invoke}></｜DSML｜{block}>"
        );
        assert!(!f.accepts(auto_opts.clone(), &missing_param));

        // Required + parallel_tool_calls: false forbids plain prose and forbids a second invoke
        let req_single = json!({
            "tools": tools,
            "tool_choice": "required",
            "parallel_tool_calls": false
        });
        assert!(!f.accepts(req_single.clone(), "Thinking.</think>Just text."));
        assert!(f.accepts(req_single.clone(), &format!("Thinking.</think>{valid_call}")));
        let double_invoke = format!(
            "Thinking.</think><｜DSML｜{block}>\n\
             <｜DSML｜{invoke} name=\"get_weather\">\
             <｜DSML｜{parameter} name=\"location\" string=\"true\">Berlin</｜DSML｜{parameter}>\
             <｜DSML｜{parameter} name=\"days\" string=\"false\">3</｜DSML｜{parameter}>\
             <｜DSML｜{parameter} name=\"meta\" string=\"false\">{{\"units\":\"celsius\"}}</｜DSML｜{parameter}>\
             </｜DSML｜{invoke}>\n\
             <｜DSML｜{invoke} name=\"free_note\"></｜DSML｜{invoke}>\n\
             </｜DSML｜{block}>"
        );
        assert!(!f.accepts(req_single, &double_invoke));

        // Non-thinking required mode (OutputStart::ToolBody, prompt already opened `<｜DSML｜...calls>`)
        let nonthink_req = json!({
            "enable_thinking": false,
            "tools": [tools[0].clone()],
            "tool_choice": "required"
        });
        let tail_only = format!(
            "\n<｜DSML｜{invoke} name=\"get_weather\">\n\
             <｜DSML｜{parameter} name=\"location\" string=\"true\">Tokyo</｜DSML｜{parameter}>\n\
             <｜DSML｜{parameter} name=\"days\" string=\"false\">2</｜DSML｜{parameter}>\n\
             <｜DSML｜{parameter} name=\"meta\" string=\"false\">{{\"units\":\"fahrenheit\"}}</｜DSML｜{parameter}>\n\
             </｜DSML｜{invoke}>\n</｜DSML｜{block}>"
        );
        assert!(f.accepts(nonthink_req, &tail_only));

        // Verify token masks and the exact arguments emitted by the output parser.
        let value = format!("literal </｜DSML｜{parameter}>");
        let completion = format!("Thinking.</think>Checking.\n\n{}", valid_call.replace("celsius", &value));
        assert!(f.accepts(auto_opts.clone(), &completion));
        let prepared = f.prepare(auto_opts.clone()).unwrap();
        // Surface spelling alone cannot close a raw parameter. Replace just
        // its DSML control ID with ordinary tokens decoding to the same text.
        let marker = f.frontend.tokenizer().token_to_id("｜DSML｜").unwrap();
        let pieces: Vec<_> = ["｜", "DSML", "｜"].into_iter().flat_map(|s| f.frontend.encode(s,false).unwrap()).collect();
        let original = f.frontend.encode(&completion, false).unwrap();
        for n in [0, 3] {
            let at = original.iter().enumerate().filter(|(_, id)| **id == marker).nth(n).unwrap().0;
            let mut ids = original.clone(); ids.splice(at..at+1, pieces.iter().copied());
            let mut g = f.prepare(auto_opts.clone()).unwrap().prompt.grammar.unwrap();
            assert!(!ids.into_iter().chain(f.config.eos_token_ids.iter().copied()).all(|id| g.advance(id).is_ok()), "split marker {n} was treated as control");
        }
        let parse_arguments = |completion: &str| {
        let mut output = flare_helios::output::OutputPipeline::new(prepared.output.clone());
        let mut decoder = f.frontend.incremental_decoder(false);
        let mut events = Vec::new();
        for id in f.frontend.encode(completion, false).unwrap() {
            events.extend(output.push(flare_helios::output::Input::Token(id)).unwrap());
            if let Some(text) = decoder.push(&[id]).unwrap() {
                events.extend(output.push(flare_helios::output::Input::Text(&text)).unwrap());
            }
        }
        let rest = decoder.finish().unwrap();
        if !rest.is_empty() {
            events.extend(output.push(flare_helios::output::Input::Text(&rest)).unwrap());
        }
        events.extend(output.finish(flare_helios::output::Termination::Eos).unwrap());
        let args_str: String = events
            .iter()
            .filter_map(|e| match e {
                flare_helios::output::Event::ToolArguments { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        serde_json::from_str::<Value>(&args_str).unwrap()
        };
        assert_eq!(parse_arguments(&completion),json!({"location":"Berlin","days":3,"meta":{"units":value}}));
        let non_strict = format!("Thinking.</think><｜DSML｜{block}><｜DSML｜{invoke} name=\"free_note\"><｜DSML｜{parameter} name=\"x\" string=\"false\">5\" pipe</｜DSML｜{parameter}></｜DSML｜{invoke}></｜DSML｜{block}>");
        assert_eq!(parse_arguments(&non_strict),json!({"x":"5\" pipe"}));
        let big_int = "123456789012345678901234567890";
        let big_opts = json!({
            "tools": [{
                "type": "function",
                "function": {
                    "name": "big_counter",
                    "strict": true,
                    "parameters": {
                        "type": "object",
                        "properties": { "n": { "type": "integer", "minimum": 1 } },
                        "required": ["n"],
                        "additionalProperties": false
                    }
                }
            }]
        });
        let big_call = format!("Thinking.</think><｜DSML｜{block}><｜DSML｜{invoke} name=\"big_counter\"><｜DSML｜{parameter} name=\"n\" string=\"false\">{big_int}</｜DSML｜{parameter}></｜DSML｜{invoke}></｜DSML｜{block}>");
        assert!(f.accepts(big_opts.clone(), &big_call));
        let big_prepared = f.prepare(big_opts).unwrap();
        let mut big_out = flare_helios::output::OutputPipeline::new(big_prepared.output);
        let mut big_dec = f.frontend.incremental_decoder(false);
        let mut big_events = Vec::new();
        for id in f.frontend.encode(&big_call, false).unwrap() {
            big_events.extend(big_out.push(flare_helios::output::Input::Token(id)).unwrap());
            if let Some(txt) = big_dec.push(&[id]).unwrap() {
                big_events.extend(big_out.push(flare_helios::output::Input::Text(&txt)).unwrap());
            }
        }
        let tail = big_dec.finish().unwrap();
        if !tail.is_empty() {
            big_events.extend(big_out.push(flare_helios::output::Input::Text(&tail)).unwrap());
        }
        big_events.extend(big_out.finish(flare_helios::output::Termination::Eos).unwrap());
        let big_args: String = big_events.iter().filter_map(|e| match e {
            flare_helios::output::Event::ToolArguments { text, .. } => Some(text.as_str()),
            _ => None,
        }).collect();
        assert_eq!(big_args, format!("{{\"n\": {big_int}}}"));
    }
}

#[test]
fn continue_final_message_prepares_streaming_nonstreaming_and_prefix_reuse_for_deepseek() {
    let parse_output = |f: &Fixture, output_cfg: flare_helios::output::OutputConfig, generated: &str| {
        let mut output = flare_helios::output::OutputPipeline::new(output_cfg);
        let mut decoder = f.frontend.incremental_decoder(false);
        let mut events = Vec::new();
        for id in f.frontend.encode(generated, false).unwrap() {
            events.extend(output.push(flare_helios::output::Input::Token(id)).unwrap());
            if let Some(text) = decoder.push(&[id]).unwrap() {
                events.extend(output.push(flare_helios::output::Input::Text(&text)).unwrap());
            }
        }
        let rest = decoder.finish().unwrap();
        if !rest.is_empty() {
            events.extend(output.push(flare_helios::output::Input::Text(&rest)).unwrap());
        }
        events.extend(output.finish(flare_helios::output::Termination::Eos).unwrap());
        let mut reasoning = String::new();
        let mut content = String::new();
        for event in events {
            match event {
                flare_helios::output::Event::Reasoning(t) => reasoning.push_str(&t),
                flare_helios::output::Event::Content(t) => content.push_str(&t),
                _ => {}
            }
        }
        (reasoning, content)
    };

    for encoder in [PromptEncoder::DeepseekV4, PromptEncoder::DeepseekV41] {
        let f = Fixture::new(encoder);
        let messages = json!([
            {
                "role": "user",
                "content": "Count from 1 to 10. Use digits separated by a comma and a space. No explanation."
            },
            {
                "role": "assistant",
                "content": "1, 2, 3, 4, 5,"
            }
        ]);

        // 1. Issue #1600 non-streaming and streaming request preparation and output parsing.
        for stream in [false, true] {
            let prepared = f
                .prepare(json!({
                    "messages": messages,
                    "continue_final_message": true,
                    "add_generation_prompt": false,
                    "chat_template_kwargs": {"enable_thinking": false},
                    "temperature": 0,
                    "max_tokens": 64,
                    "stream": stream
                }))
                .unwrap();
            assert!(
                prepared
                    .rendered_prompt
                    .ends_with("<｜Assistant｜></think>1, 2, 3, 4, 5,"),
                "{encoder:?} stream={stream}: {}",
                prepared.rendered_prompt
            );
            assert!(
                !prepared.rendered_prompt.contains("<｜end▁of▁sentence｜>"),
                "{encoder:?}"
            );
            assert_eq!(
                prepared.rendered_prompt.matches("<｜Assistant｜>").count(),
                1,
                "{encoder:?}"
            );
            assert_eq!(prepared.output.content.start, OutputStart::Content);
            let (reasoning, content) = parse_output(&f, prepared.output, " 6, 7, 8, 9, 10");
            assert!(reasoning.is_empty(), "{encoder:?}");
            assert_eq!(content, " 6, 7, 8, 9, 10", "{encoder:?}");
        }

        // Omitted add_generation_prompt matches explicit add_generation_prompt=false.
        let explicit = f
            .prepare(json!({
                "messages": messages,
                "continue_final_message": true,
                "add_generation_prompt": false,
                "chat_template_kwargs": {"enable_thinking": false}
            }))
            .unwrap();
        let omitted = f
            .prepare(json!({
                "messages": messages,
                "continue_final_message": true,
                "chat_template_kwargs": {"enable_thinking": false}
            }))
            .unwrap();
        assert_eq!(omitted.rendered_prompt, explicit.rendered_prompt);
        assert_eq!(omitted.prompt.tokens, explicit.prompt.tokens);

        // 2. Partial reasoning_content continuation starts in OutputStart::Reasoning and streams both channels.
        let partial_reasoning = json!([
            {"role": "user", "content": "Solve"},
            {"role": "assistant", "reasoning_content": "step 1", "content": ""}
        ]);
        let r_req = f
            .prepare(json!({
                "messages": partial_reasoning,
                "continue_final_message": "reasoning_content",
                "add_generation_prompt": false,
                "thinking_token_budget": 16,
                "max_tokens": 32
            }))
            .unwrap();
        assert!(
            r_req.rendered_prompt.ends_with("<｜Assistant｜><think>step 1"),
            "{encoder:?}: {}",
            r_req.rendered_prompt
        );
        assert_eq!(r_req.output.content.start, OutputStart::Reasoning);
        assert!(r_req.prompt.reasoning_cut.is_some(), "{encoder:?}");
        let (reasoning, content) = parse_output(&f, r_req.output, ", step 2</think>Answer is 42.");
        assert_eq!(reasoning, ", step 2", "{encoder:?}");
        assert_eq!(content, "Answer is 42.", "{encoder:?}");

        // 3. Continuing "content" with reasoning_content and empty content closes </think> and skips thinking budget.
        let c_req = f
            .prepare(json!({
                "messages": partial_reasoning,
                "continue_final_message": "content",
                "add_generation_prompt": false,
                "thinking_token_budget": 16,
                "max_tokens": 32
            }))
            .unwrap();
        assert!(
            c_req
                .rendered_prompt
                .ends_with("<｜Assistant｜><think>step 1</think>"),
            "{encoder:?}: {}",
            c_req.rendered_prompt
        );
        assert_eq!(c_req.output.content.start, OutputStart::Content);
        assert!(c_req.prompt.reasoning_cut.is_none(), "{encoder:?}");

        // 4. Spelled control tokens inside continued text or reasoning must not spoof OutputStart.
        let spoofed_reasoning = f
            .prepare(json!({
                "messages": [
                    {"role": "user", "content": "Check"},
                    {"role": "assistant", "reasoning_content": "literal </think> inside thought", "content": ""}
                ],
                "continue_final_message": "reasoning_content",
                "thinking_token_budget": 16,
                "max_tokens": 32
            }))
            .unwrap();
        assert_eq!(spoofed_reasoning.output.content.start, OutputStart::Reasoning);
        assert!(spoofed_reasoning.prompt.reasoning_cut.is_some(), "{encoder:?}");

        let spoofed_content = f
            .prepare(json!({
                "messages": [
                    {"role": "user", "content": "Check"},
                    {"role": "assistant", "content": "literal <think> and <｜DSML｜ calls>"}
                ],
                "continue_final_message": true,
                "chat_template_kwargs": {"enable_thinking": false},
                "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
            }))
            .unwrap();
        assert_eq!(spoofed_content.output.content.start, OutputStart::Content);

        // 5. Structured output still rejects continue_final_message, matching sibling frontends.
        assert!(
            f.prepare(json!({
                "messages": messages,
                "continue_final_message": true,
                "add_generation_prompt": false,
                "response_format": {"type": "json_object"}
            }))
            .is_err()
        );
    }
}
