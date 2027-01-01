/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! GLM and Hy think envelopes and raw-string/JSON argument tags from the chat template.

use crate::{
    Result,
    output::tagged::{Candidate, RawArguments, ToolDialect, parameter_value, strict_nonstring_raw},
};
use serde_json::Value;

#[cfg(test)]
use crate::output::tagged::{OutputConfig, TaggedOutput};

/// The argument tags that `ArgumentTags::parse` reads. They are markers of the parser that
/// `ToolDialect` does not carry; `OutputPipeline::declared_markers` lists them.
pub(crate) const ARGUMENT_MARKERS: [&str; 4] =
    ["<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"];

/// The argument tags that `HyArgumentTags::parse` reads.
pub(crate) const HY_ARGUMENT_MARKERS: [&str; 4] = [
    "<arg_key:opensource>",
    "</arg_key:opensource>",
    "<arg_value:opensource>",
    "</arg_value:opensource>",
];

const HY_CALL_OPEN: &str = "<tool_call:opensource>";
const HY_CALL_CLOSE: &str = "</tool_call:opensource>";

fn parse_argument_body(
    body: &str,
    tools: &[Value],
    key_open: &str,
    key_close: &str,
    value_open: &str,
    value_close: &str,
    label: &str,
    eos: bool,
) -> Result<Candidate> {
    let body = body.trim();
    let split = body.find(key_open).unwrap_or(body.len());
    let name = body[..split].trim();
    if name.is_empty() {
        return Err("tool function name is empty".into());
    }
    if eos && name.chars().any(|c| c == '<' || c == '>' || c.is_whitespace()) {
        return Err(format!("incomplete {label} tool call").into());
    }
    let mut rest = &body[split..];
    let (name, function) = crate::output::resolve_tool(tools, name);
    let strict = function.is_some_and(|f| f["strict"].as_bool() == Some(true));
    if eos && strict {
        return Err(format!("incomplete strict {label} tool call").into());
    }
    if eos && rest.trim().is_empty() {
        return Err(format!("incomplete {label} tool call").into());
    }
    let parameters = function.and_then(|function| function.get("parameters"));
    let mut work = super::tagged::SchemaWork::new(parameters);
    let mut arguments = RawArguments::new();
    while !rest.trim().is_empty() {
        let key = rest
            .trim_start()
            .strip_prefix(key_open)
            .ok_or_else(|| format!("{label} tool call requires an argument key"))?;
        let (key, tail) = key
            .split_once(key_close)
            .ok_or_else(|| format!("unterminated {label} argument key"))?;
        if key.is_empty() || arguments.contains_key(key) {
            return Err(format!("{label} argument names must be nonempty and unique").into());
        }
        let value = tail
            .trim_start()
            .strip_prefix(value_open)
            .ok_or_else(|| format!("{label} argument requires a value tag"))?;
        work.reset_budget();
        let schema = parameters.and_then(|p| super::tagged::lookup_property(p, key, &mut work));
        let Ok(container) =
            super::tagged::container_parameter(value, schema.filter(|_| strict), &mut work)
        else {
            return Ok(Candidate::InJsonString);
        };
        if let Some((parsed, remaining)) = container
            && let Some(next) = remaining.strip_prefix(value_close)
        {
            arguments.insert(key.to_owned(), parsed);
            rest = next;
            continue;
        }
        let Some((value, tail)) = value.split_once(value_close) else {
            return Ok(Candidate::IncompleteValue);
        };
        if let Some(raw_json) =
            strict_nonstring_raw(value, schema.filter(|_| strict), &mut work)
        {
            arguments.insert(key.to_owned(), raw_json);
        } else {
            arguments
                .insert_value(key.to_owned(), &parameter_value(value, schema, &mut work)?)?;
        }
        rest = tail;
    }
    Ok(Candidate::Complete(vec![(
        name.to_owned(),
        arguments.to_json_string()?,
    )]))
}

fn starts_argument_call(text: &str, open: &str, key_open: &str, close: &str) -> Option<bool> {
    // Calls continue with the function name and an argument key or closing tag;
    // quoted tags followed by prose remain text.
    let text = text.strip_prefix(open).unwrap_or(text).trim_start();
    if text.is_empty() {
        return None;
    }
    let end = text.find(|c: char| c == '<' || c == '>' || c.is_whitespace())?;
    if end == 0 {
        return Some(false);
    }
    let next = text[end..].trim_start();
    if [key_open, close].iter().any(|tag| next.starts_with(tag)) {
        Some(true)
    } else if [key_open, close].iter().any(|tag| tag.starts_with(next)) {
        None
    } else {
        Some(false)
    }
}

pub struct ArgumentTags;
impl ArgumentTags {
    fn parse_body(body: &str, tools: &[Value], eos: bool) -> Result<Candidate> {
        parse_argument_body(
            body,
            tools,
            "<arg_key>",
            "</arg_key>",
            "<arg_value>",
            "</arg_value>",
            "GLM",
            eos,
        )
    }
}
impl ToolDialect for ArgumentTags {
    type State = ();
    const NAME: &'static str = "GLM";
    const TRIM_NEWLINES: bool = false;
    const OPEN: &'static str = "<tool_call>";
    const CLOSE: &'static str = "</tool_call>";

    fn parse(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        match Self::parse_body(body, tools, false)? {
            Candidate::Complete(calls) => Ok(calls),
            Candidate::InJsonString => Err("incomplete JSON argument".into()),
            Candidate::IncompleteValue => Err("unterminated GLM argument value".into()),
        }
    }
    fn parse_candidate(body: &str, tools: &[Value]) -> Result<Candidate> {
        Self::parse_body(body, tools, false)
    }
    fn scan_value_end(tail: &str) -> std::result::Result<usize, usize> {
        const CLOSE: &str = "</arg_value>";
        match tail.find(CLOSE) {
            Some(at) => Ok(at + CLOSE.len()),
            None => Err(tail.len() - super::tagged::partial_marker(tail, &[CLOSE])),
        }
    }
    fn parse_eos(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        match Self::parse_body(body, tools, true)? {
            Candidate::Complete(calls) => Ok(calls),
            Candidate::InJsonString | Candidate::IncompleteValue => {
                Err("incomplete GLM tool call".into())
            }
        }
    }
    fn starts_call(text: &str) -> Option<bool> {
        starts_argument_call(text, Self::OPEN, "<arg_key>", Self::CLOSE)
    }
}

pub struct HyArgumentTags;
impl ToolDialect for HyArgumentTags {
    type State = ();
    const NAME: &'static str = "Hy";
    const TRIM_NEWLINES: bool = false;
    const OPEN: &'static str = "<tool_calls:opensource>";
    const CLOSE: &'static str = "</tool_calls:opensource>";
    const FUNCTION: Option<(&'static str, &'static str)> = Some((HY_CALL_OPEN, HY_CALL_CLOSE));

    fn parse(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        match Self::parse_candidate(body, tools)? {
            Candidate::Complete(calls) => Ok(calls),
            Candidate::InJsonString => Err("incomplete JSON argument".into()),
            Candidate::IncompleteValue => Err("unterminated Hy argument value".into()),
        }
    }
    fn parse_candidate(body: &str, tools: &[Value]) -> Result<Candidate> {
        let rest = body.trim();
        if rest.is_empty() {
            return Ok(Candidate::Complete(Vec::new()));
        }
        let after_open = rest
            .strip_prefix(HY_CALL_OPEN)
            .ok_or("Hy tool call requires a <tool_call:opensource> tag")?;
        if let Some(inner) = after_open.strip_suffix(HY_CALL_CLOSE) {
            return parse_argument_body(
                inner,
                tools,
                HY_ARGUMENT_MARKERS[0],
                HY_ARGUMENT_MARKERS[1],
                HY_ARGUMENT_MARKERS[2],
                HY_ARGUMENT_MARKERS[3],
                "Hy",
                false,
            );
        }
        match parse_argument_body(
            after_open,
            tools,
            HY_ARGUMENT_MARKERS[0],
            HY_ARGUMENT_MARKERS[1],
            HY_ARGUMENT_MARKERS[2],
            HY_ARGUMENT_MARKERS[3],
            "Hy",
            false,
        ) {
            Ok(incomplete @ (Candidate::InJsonString | Candidate::IncompleteValue)) => {
                Ok(incomplete)
            }
            _ => Err("unterminated Hy tool call".into()),
        }
    }
    fn scan_value_end(tail: &str) -> std::result::Result<usize, usize> {
        const CLOSE: &str = HY_ARGUMENT_MARKERS[3];
        match tail.find(CLOSE) {
            Some(at) => Ok(at + CLOSE.len()),
            None => Err(tail.len() - super::tagged::partial_marker(tail, &[CLOSE])),
        }
    }
    fn parse_eos(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        let rest = body.trim();
        let after_open = rest
            .strip_prefix(HY_CALL_OPEN)
            .ok_or("incomplete Hy tool call")?;
        let inner = after_open.strip_suffix(HY_CALL_CLOSE).unwrap_or(after_open);
        match parse_argument_body(
            inner,
            tools,
            HY_ARGUMENT_MARKERS[0],
            HY_ARGUMENT_MARKERS[1],
            HY_ARGUMENT_MARKERS[2],
            HY_ARGUMENT_MARKERS[3],
            "Hy",
            true,
        )? {
            Candidate::Complete(calls) => Ok(calls),
            Candidate::InJsonString | Candidate::IncompleteValue => {
                Err("incomplete Hy tool call".into())
            }
        }
    }
    fn starts_call(text: &str) -> Option<bool> {
        if let Some(after_outer) = text.strip_prefix(Self::OPEN) {
            let next = after_outer.trim_start();
            if next.is_empty() {
                return None;
            }
            if next.starts_with(HY_CALL_OPEN) {
                return starts_argument_call(next, HY_CALL_OPEN, HY_ARGUMENT_MARKERS[0], HY_CALL_CLOSE);
            }
            if HY_CALL_OPEN.starts_with(next) {
                return None;
            }
            return Some(false);
        }
        starts_argument_call(text, HY_CALL_OPEN, HY_ARGUMENT_MARKERS[0], HY_CALL_CLOSE)
    }
}

#[cfg(test)]
type ArgumentTagOutput = TaggedOutput<ArgumentTags>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        output::{Input, ModelOutput, Termination},
        server::output::Accumulator,
    };
    use serde_json::json;

    fn config() -> OutputConfig {
        OutputConfig {
            structured: false,
            start: crate::output::tagged::OutputStart::Reasoning,
            tools: vec![json!({"type":"function", "function": {
            "name":"run", "parameters":{"type":"object", "properties":{
                "text":{"type":"string"}, "count":{"type":"integer"}, "enabled":{"type":"boolean"},
                "items":{"type":"array"}, "options":{"type":"object"}, "empty":{"type":"null"}
            }}}})],
        }
    }

    #[test]
    fn declared_markers_are_the_tags_the_parser_reads() {
        let [key, key_end, value, value_end] = ARGUMENT_MARKERS;
        let parsed = ArgumentTags::parse(
            &format!("run{key}text{key_end}{value}hello{value_end}"),
            &config().tools,
        )
        .unwrap();
        assert_eq!(
            parsed,
            [("run".to_owned(), r#"{"text":"hello"}"#.to_owned())]
        );
        let syntax = serde_json::from_str::<crate::model::PreparedContract>(include_str!(
            "../../tests/support/contracts/glm53.json"
        ))
        .unwrap()
        .frontend;
        let declared = crate::output::OutputPipeline::declared_markers(&syntax);
        assert!(
            ARGUMENT_MARKERS.iter().all(|tag| declared.contains(tag)),
            "{declared:?}"
        );
    }

    #[test]
    fn split_streams_preserve_reasoning_and_decode_typed_tool_arguments() {
        let text = "\nreason α\n</think>\nAnswer\n<tool_call>run<arg_key>text</arg_key><arg_value>\nhello α\n</arg_value><arg_key>count</arg_key><arg_value>2</arg_value><arg_key>enabled</arg_key><arg_value>true</arg_value><arg_key>items</arg_key><arg_value>[1,2]</arg_value><arg_key>options</arg_key><arg_value>{\"x\":1}</arg_value><arg_key>empty</arg_key><arg_value>null</arg_value></tool_call><tool_call>run</tool_call>\nend";
        for boundary in text
            .char_indices()
            .map(|(index, _)| index)
            .chain([text.len()])
        {
            let mut parser = ArgumentTagOutput::new(config());
            let mut output = Accumulator::new("test".into());
            output
                .apply(parser.push(Input::Text(&text[..boundary])).unwrap())
                .unwrap();
            output
                .apply(parser.push(Input::Text(&text[boundary..])).unwrap())
                .unwrap();
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let message = output.message();
            assert_eq!(message["reasoning_content"], "\nreason α\n");
            assert_eq!(message["content"], "\nAnswer\n\nend");
            let calls = message["tool_calls"].as_array().unwrap();
            assert_eq!(calls.len(), 2);
            assert_eq!(calls[0]["function"]["name"], "run");
            let arguments: Value =
                serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(
                arguments,
                json!({"text":"\nhello α\n", "count":2, "enabled":true, "items":[1,2], "options":{"x":1}, "empty":null})
            );
            assert_eq!(calls[1]["function"]["arguments"], "{}");
        }
    }

    #[test]
    fn malformed_calls_fail() {
        for body in [
            "",
            "run<arg_key></arg_key><arg_value>x</arg_value>",
            "run<arg_key>text</arg_key><arg_value>a</arg_value><arg_key>text</arg_key><arg_value>b</arg_value>",
            "run<arg_key>text</arg_key><arg_value>unfinished",
            "run<arg_key>x</arg_key>text",
        ] {
            assert!(
                ArgumentTags::parse(body, &config().tools).is_err(),
                "{body}"
            );
        }
    }

    #[test]
    fn invalid_type_declarations_fail_unless_a_valid_branch_matches() {
        let tools = vec![json!({"type":"function", "function": {
        "name":"run", "parameters":{"type":"object", "properties":{
            "bad":{"type":42}, "union":{"anyOf":[{"type":42}]},
            "mixed":{"oneOf":[{"type":42},{"type":"integer"}]}
        }}}})];
        let call = |key: &str, value: &str| {
            ArgumentTags::parse(
                &format!("run<arg_key>{key}</arg_key><arg_value>{value}</arg_value>"),
                &tools,
            )
        };
        for (key, value) in [("bad", "123"), ("union", "123"), ("mixed", "two")] {
            assert!(call(key, value).is_err(), "{key}={value}");
        }
        assert_eq!(call("mixed", "123").unwrap()[0].1, "{\"mixed\":123}");
    }

    #[test]
    fn mismatched_argument_types_retain_generated_values_without_coercion() {
        let tools = vec![json!({"type":"function", "function": {
        "name":"run", "parameters":{"type":"object", "properties":{
            "count":{"type":"integer"}, "enabled":{"type":"boolean"},
            "items":{"type":"array"}, "choice":{"anyOf":[{"type":"integer"},{"type":"null"}]},
            "listed":{"anyOf":[{"type":"object"},{"type":"string"}]}
        }}}})];
        let text = "</think><tool_call>run<arg_key>enabled</arg_key><arg_value>\"true\"</arg_value><arg_key>count</arg_key><arg_value>two</arg_value><arg_key>items</arg_key><arg_value>2.5</arg_value><arg_key>choice</arg_key><arg_value>false</arg_value><arg_key>listed</arg_key><arg_value>3</arg_value></tool_call>";
        for split in text.char_indices().map(|(at, _)| at) {
            let mut parser = ArgumentTagOutput::new(OutputConfig {
                tools: tools.clone(),
                ..config()
            });
            let mut output = Accumulator::new("test".into());
            for part in [&text[..split], &text[split..]] {
                output
                    .apply(parser.push(Input::Text(part)).unwrap())
                    .unwrap();
            }
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let message = output.message();
            let arguments: Value = serde_json::from_str(
                message["tool_calls"][0]["function"]["arguments"]
                    .as_str()
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(
                arguments,
                json!({"enabled":"true", "count":"two", "items":2.5, "choice":false, "listed":"3"}),
                "split {split}"
            );
        }
    }

    #[test]
    fn prose_tool_tag_mentions_remain_answer_text() {
        let call = "<tool_call>run<arg_key>text</arg_key><arg_value>x</arg_value></tool_call>";
        for (text, content, calls) in [
            (
                "</think>The `<tool_call>` tag wraps calls. END".to_owned(),
                "The `<tool_call>` tag wraps calls. END",
                0,
            ),
            (
                "</think>Write <tool_call> or `<tool_call>run` literally.".to_owned(),
                "Write <tool_call> or `<tool_call>run` literally.",
                0,
            ),
            (
                format!("</think>Quote `<tool_call>` here.\n{call}"),
                "Quote `<tool_call>` here.\n",
                1,
            ),
        ] {
            for split in text.char_indices().map(|(at, _)| at) {
                let mut parser = ArgumentTagOutput::new(config());
                let mut output = Accumulator::new("test".into());
                for part in [&text[..split], &text[split..]] {
                    output
                        .apply(parser.push(Input::Text(part)).unwrap())
                        .unwrap();
                }
                output
                    .apply(parser.finish(Termination::Eos).unwrap())
                    .unwrap();
                output.finish().unwrap();
                let message = output.message();
                assert_eq!(message["content"], content, "{text:?} at {split}");
                let tools = message["tool_calls"]
                    .as_array()
                    .map_or(&[][..], Vec::as_slice);
                assert_eq!(tools.len(), calls, "{text:?} at {split}");
                if let Some(tool) = tools.first() {
                    assert_eq!(tool["function"]["name"], "run");
                    assert_eq!(tool["function"]["arguments"], "{\"text\":\"x\"}");
                }
            }
        }
    }

    #[test]
    fn truncation_and_structured_output_keep_protocol_semantics() {
        let mut parser = ArgumentTagOutput::new(config());
        parser
            .push(Input::Text("</think><tool_call>run<arg_key>text</arg_key>"))
            .unwrap();
        assert!(parser.finish(Termination::OutputLimit).unwrap().is_empty());
        let mut parser = ArgumentTagOutput::new(OutputConfig {
            structured: true,
            start: crate::output::tagged::OutputStart::Content,
            ..config()
        });
        assert_eq!(
            parser
                .push(Input::Text("<think>{\"x\":1}</think>"))
                .unwrap(),
            vec![crate::output::Event::Content(
                "<think>{\"x\":1}</think>".into()
            )]
        );
    }

    #[test]
    fn unclosed_eos_calls_recover_complete_arguments_across_every_utf8_split() {
        let cases: &[(&str, crate::output::tagged::OutputStart, Option<&str>, Option<&str>, &[(&str, Value)])] = &[
            (
                "\nreason α\n</think><tool_call>run<arg_key>text</arg_key><arg_value>\nhello α\n</arg_value><arg_key>count</arg_key><arg_value>2</arg_value><arg_key>enabled</arg_key><arg_value>true</arg_value><arg_key>items</arg_key><arg_value>[1,2]</arg_value><arg_key>options</arg_key><arg_value>{\"x\":1}</arg_value><arg_key>empty</arg_key><arg_value>null</arg_value>",
                crate::output::tagged::OutputStart::Reasoning,
                Some("\nreason α\n"),
                None,
                &[(
                    "run",
                    json!({"text":"\nhello α\n", "count":2, "enabled":true, "items":[1,2], "options":{"x":1}, "empty":null}),
                )],
            ),
            (
                "</think>\nChecking.\n<tool_call>run\n<arg_key>text</arg_key>\n<arg_value></arg_value>\n",
                crate::output::tagged::OutputStart::Reasoning,
                None,
                Some("\nChecking.\n"),
                &[("run", json!({"text":""}))],
            ),
            (
                "</think><tool_call>run<arg_key>text</arg_key><arg_value>literal <arg_key>k</arg_key> value</arg_value>",
                crate::output::tagged::OutputStart::Reasoning,
                None,
                None,
                &[("run", json!({"text":"literal <arg_key>k</arg_key> value"}))],
            ),
            (
                "</think><tool_call>undeclared_fn<arg_key>count</arg_key><arg_value>7</arg_value>",
                crate::output::tagged::OutputStart::Reasoning,
                None,
                None,
                &[("undeclared_fn", json!({"count":"7"}))],
            ),
            (
                "</think>First.\n<tool_call>run<arg_key>count</arg_key><arg_value>1</arg_value></tool_call>\nSecond.\n<tool_call>run<arg_key>count</arg_key><arg_value>2</arg_value>",
                crate::output::tagged::OutputStart::Reasoning,
                None,
                Some("First.\n\nSecond.\n"),
                &[
                    ("run", json!({"count":1})),
                    ("run", json!({"count":2})),
                ],
            ),
            (
                "run<arg_key>text</arg_key><arg_value>prefilled</arg_value>\n",
                crate::output::tagged::OutputStart::ToolBody,
                None,
                None,
                &[("run", json!({"text":"prefilled"}))],
            ),
        ];
        for &(text, start, reasoning, content, expected_calls) in cases {
            for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
                let mut parser = ArgumentTagOutput::new(OutputConfig { start, ..config() });
                let mut output = Accumulator::new("eos".into());
                for part in [&text[..split], &text[split..]] {
                    output
                        .apply(parser.push(Input::Text(part)).unwrap())
                        .unwrap();
                }
                output
                    .apply(parser.finish(Termination::Eos).unwrap())
                    .unwrap();
                output.finish().unwrap();
                let message = output.message();
                assert_eq!(
                    message.get("reasoning_content").and_then(Value::as_str),
                    reasoning,
                    "{text:?} split {split}"
                );
                assert_eq!(
                    message.get("content").and_then(Value::as_str),
                    content,
                    "{text:?} split {split}"
                );
                let calls = message["tool_calls"].as_array().unwrap();
                assert_eq!(calls.len(), expected_calls.len(), "{text:?} split {split}");
                for (index, ((name, expected_args), call)) in
                    expected_calls.iter().zip(calls.iter()).enumerate()
                {
                    assert_eq!(call["function"]["name"], *name, "{text:?} split {split}");
                    let args: Value =
                        serde_json::from_str(call["function"]["arguments"].as_str().unwrap())
                            .unwrap();
                    assert_eq!(&args, expected_args, "{text:?} split {split} call {index}");
                }
            }
        }
        // Implicit reasoning end when `<tool_call>` is declared as a terminal marker.
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.tools = Some(crate::model::contract::ToolParser {
            kind: crate::model::contract::ToolParserKind::GlmArgumentTags,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        syntax.reasoning = Some(crate::model::contract::ReasoningParser {
            kind: crate::model::contract::ReasoningParserKind::ThinkTags,
            open: "<think>".into(),
            close: "</think>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec!["<tool_call>".into()],
        });
        let implicit = "Need to run.<tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value>";
        for split in implicit.char_indices().map(|(at, _)| at) {
            let mut parser = crate::output::OutputPipeline::new(crate::output::OutputConfig {
                syntax: syntax.clone(),
                control_tokens: vec![],
                content: config(),
                structured_allows_tools: false,
            });
            let mut output = Accumulator::new("implicit".into());
            for part in [&implicit[..split], &implicit[split..]] {
                output
                    .apply(parser.push(Input::Text(part)).unwrap())
                    .unwrap();
            }
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let message = output.message();
            assert_eq!(message["reasoning_content"], "Need to run.", "split {split}");
            assert_eq!(message["tool_calls"][0]["function"]["name"], "run");
            assert_eq!(
                message["tool_calls"][0]["function"]["arguments"],
                r#"{"text":"ok"}"#
            );
        }
        // Undecided opener during implicit reasoning end still errors and never fabricates.
        let mut parser = crate::output::OutputPipeline::new(crate::output::OutputConfig {
            syntax,
            control_tokens: vec![],
            content: config(),
            structured_allows_tools: false,
        });
        parser
            .push(Input::Text("Need to run.<tool_call>run"))
            .unwrap();
        assert!(parser.finish(Termination::Eos).is_err());
    }

    #[test]
    fn unclosed_eos_calls_reject_incomplete_truncated_strict_and_undecided_inputs() {
        for incomplete in [
            "</think><tool_call>",
            "</think><tool_call>   ",
            "</think><tool_call>run",
            "</think><tool_call>run   ",
            "</think><tool_call>run<arg",
            "</think><tool_call>run</tool",
            "</think>Write <tool_call>run",
            "</think><tool_call>run<arg_key>text</arg_key>",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>unfinished",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value></tool",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value>trailing",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value><arg_key>count",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value><arg_key>count</arg_key><arg_value>2",
            "</think><tool_call>run<arg_key></arg_key><arg_value>a</arg_value>",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>a</arg_value><arg_key>text</arg_key><arg_value>b</arg_value>",
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>a</arg_value><tool_call>run<arg_key>text</arg_key><arg_value>b</arg_value>",
        ] {
            for split in incomplete.char_indices().map(|(at, _)| at) {
                let mut parser = ArgumentTagOutput::new(config());
                let pushed = parser
                    .push(Input::Text(&incomplete[..split]))
                    .and_then(|_| parser.push(Input::Text(&incomplete[split..])));
                assert!(
                    pushed.is_err() || parser.finish(Termination::Eos).is_err(),
                    "{incomplete:?} at split {split}"
                );
            }
        }
        // OutputStart::ToolBody rejects bare or malformed function names at EOS.
        for body in [
            "run",
            "run<arg",
            "bad name<arg_key>text</arg_key><arg_value>x</arg_value>",
            "bad<name<arg_key>text</arg_key><arg_value>x</arg_value>",
            "bad>name<arg_key>text</arg_key><arg_value>x</arg_value>",
        ] {
            let mut parser = ArgumentTagOutput::new(OutputConfig {
                start: crate::output::tagged::OutputStart::ToolBody,
                ..config()
            });
            parser.push(Input::Text(body)).unwrap();
            assert!(parser.finish(Termination::Eos).is_err(), "{body:?}");
        }
        // Strict tools still require explicit `</tool_call>` at EOS while non-strict siblings recover.
        let mixed_tools = vec![
            json!({"type":"function", "function": {
                "name":"strict_run", "strict":true,
                "parameters":{"type":"object", "additionalProperties":false, "required":["text"],
                    "properties":{"text":{"type":"string"}}}
            }}),
            json!({"type":"function", "function": {
                "name":"loose_run",
                "parameters":{"type":"object", "properties":{"text":{"type":"string"}}}
            }}),
        ];
        let mut strict_parser = ArgumentTagOutput::new(OutputConfig {
            tools: mixed_tools.clone(),
            ..config()
        });
        strict_parser
            .push(Input::Text(
                "</think><tool_call>strict_run<arg_key>text</arg_key><arg_value>ok</arg_value>",
            ))
            .unwrap();
        assert!(strict_parser.finish(Termination::Eos).is_err());

        let mut loose_parser = ArgumentTagOutput::new(OutputConfig {
            tools: mixed_tools,
            ..config()
        });
        loose_parser
            .push(Input::Text(
                "</think><tool_call>loose_run<arg_key>text</arg_key><arg_value>ok</arg_value>",
            ))
            .unwrap();
        let events = loose_parser.finish(Termination::Eos).unwrap();
        assert_eq!(
            events,
            vec![
                crate::output::Event::ToolBegin {
                    index: 0,
                    name: "loose_run".into(),
                    id: None,
                },
                crate::output::Event::ToolArguments {
                    index: 0,
                    text: r#"{"text":"ok"}"#.into(),
                },
                crate::output::Event::ToolEnd { index: 0 },
            ]
        );
        // Non-EOS termination causes always omit unclosed calls, even when arguments are closed.
        for cause in [
            Termination::OutputLimit,
            Termination::UserStop,
            Termination::Cancelled,
            Termination::ExecutionError,
        ] {
            let mut parser = ArgumentTagOutput::new(config());
            parser
                .push(Input::Text(
                    "</think><tool_call>run<arg_key>text</arg_key><arg_value>ok</arg_value>",
                ))
                .unwrap();
            assert!(parser.finish(cause).unwrap().is_empty(), "{cause:?}");
        }
    }

    #[test]
    fn starts_call_is_prefix_monotonic_and_never_confirms_bare_names() {
        const TOKENS: [&str; 10] = [
            "run",
            " ",
            "\n",
            "<arg_key>",
            "</tool_call>",
            "<arg",
            "</tool",
            "<",
            ">",
            "α",
        ];
        // Exhaustively check all 1..=3 token sequences after `<tool_call>` at every
        // UTF-8 prefix/extension boundary pair.
        let mut samples = Vec::new();
        for &a in &TOKENS {
            samples.push(format!("<tool_call>{a}"));
            for &b in &TOKENS {
                samples.push(format!("<tool_call>{a}{b}"));
                for &c in &TOKENS {
                    samples.push(format!("<tool_call>{a}{b}{c}"));
                }
            }
        }
        let (mut saw_true, mut saw_false, mut saw_none) = (false, false, false);
        for full in &samples {
            let mut prev: Option<bool> = None;
            for (at, _) in full.char_indices().chain([(full.len(), '\0')]) {
                if at < ArgumentTags::OPEN.len() {
                    continue;
                }
                let prefix = &full[..at];
                let decision = ArgumentTags::starts_call(prefix);
                match decision {
                    Some(true) => saw_true = true,
                    Some(false) => saw_false = true,
                    None => saw_none = true,
                }
                if let Some(settled) = prev {
                    assert_eq!(
                        decision,
                        Some(settled),
                        "non-monotonic starts_call transition on {full:?} at {at} ({prefix:?})"
                    );
                }
                if !prefix.contains("<arg_key>") && !prefix.contains("</tool_call>") {
                    assert_ne!(
                        decision,
                        Some(true),
                        "confirmed without delimiter on {prefix:?}"
                    );
                }
                prev = prev.or(decision);
            }
        }
        assert!(saw_true && saw_false && saw_none);
    }

    #[test]
    fn unconstrained_and_union_schemas_preserve_json_values() {
        let tools = [json!({
            "type": "function",
            "function": {
                "name": "apply_filters",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filters": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "column": {"type": "string"},
                                    "value": {}
                                }
                            }
                        },
                        "any_val": {},
                        "described": {"description": "Any value"},
                        "str_or_any": {"anyOf": [{"type": "string"}, {}]},
                        "str_or_arr": {"anyOf": [{"type": "string"}, {"type": "array"}]},
                        "type_list": {"type": ["string", "array"]},
                        "all_str": {"allOf": [{"description": "text"}, {"type": "string"}]},
                        "str_enum": {"enum": ["1", "2"]},
                        "str_const": {"const": "1"},
                        "plain": {}
                    },
                    "additionalProperties": true
                }
            }
        })];
        let body = concat!(
            "apply_filters",
            "<arg_key>filters</arg_key><arg_value>[{\"column\":\"name\",\"value\":[\"user_input\"]}]</arg_value>",
            "<arg_key>any_val</arg_key><arg_value>[\"user_input\"]</arg_value>",
            "<arg_key>described</arg_key><arg_value>{\"k\":1}</arg_value>",
            "<arg_key>str_or_any</arg_key><arg_value>[1,2]</arg_value>",
            "<arg_key>str_or_arr</arg_key><arg_value>[\"a\"]</arg_value>",
            "<arg_key>type_list</arg_key><arg_value>[\"b\"]</arg_value>",
            "<arg_key>all_str</arg_key><arg_value>[1,2]</arg_value>",
            "<arg_key>str_enum</arg_key><arg_value>1</arg_value>",
            "<arg_key>str_const</arg_key><arg_value>1</arg_value>",
            "<arg_key>plain</arg_key><arg_value>plain text</arg_value>",
            "<arg_key>extra</arg_key><arg_value>[\"from_additional\"]</arg_value>"
        );
        let calls = ArgumentTags::parse(body, &tools).unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].1).unwrap(),
            json!({
                "filters": [{"column": "name", "value": ["user_input"]}],
                "any_val": ["user_input"],
                "described": {"k": 1},
                "str_or_any": [1, 2],
                "str_or_arr": ["a"],
                "type_list": ["b"],
                "all_str": "[1,2]",
                "str_enum": "1",
                "str_const": "1",
                "plain": "plain text",
                "extra": ["from_additional"]
            })
        );
    }

    #[test]
    fn literal_closing_tool_tag_inside_argument_values_parses_across_every_split() {
        let cases: &[(&str, &[(&str, Value)])] = &[
            (
                "</think><tool_call>run<arg_key>text</arg_key><arg_value>grep </tool_call> pattern</arg_value></tool_call>",
                &[("run", json!({"text": "grep </tool_call> pattern"}))],
            ),
            (
                "</think><tool_call>run<arg_key>text</arg_key><arg_value></tool_call></arg_value></tool_call>",
                &[("run", json!({"text": "</tool_call>"}))],
            ),
            (
                r#"</think><tool_call>run<arg_key>text</arg_key><arg_value>match "</tool_call>" and '</tool_call>'</arg_value></tool_call>"#,
                &[(
                    "run",
                    json!({"text": r#"match "</tool_call>" and '</tool_call>'"#}),
                )],
            ),
            (
                r#"</think><tool_call>run<arg_key>count</arg_key><arg_value>3</arg_value><arg_key>options</arg_key><arg_value>{"end":"</tool_call>"}</arg_value><arg_key>text</arg_key><arg_value>after </tool_call> end</arg_value></tool_call>"#,
                &[(
                    "run",
                    json!({"count": 3, "options": {"end": "</tool_call>"}, "text": "after </tool_call> end"}),
                )],
            ),
            (
                "</think><tool_call>run<arg_key>text</arg_key><arg_value>a</tool_call>b</arg_value></tool_call><tool_call>run<arg_key>count</arg_key><arg_value>2</arg_value></tool_call>",
                &[
                    ("run", json!({"text": "a</tool_call>b"})),
                    ("run", json!({"count": 2})),
                ],
            ),
            (
                "</think><tool_call>run<arg_key>text</arg_key><arg_value>a</tool_call>b</arg_value>",
                &[("run", json!({"text": "a</tool_call>b"}))],
            ),
        ];
        for &(text, expected_calls) in cases {
            for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
                let mut parser = ArgumentTagOutput::new(config());
                let mut output = Accumulator::new("literal-close".into());
                for part in [&text[..split], &text[split..]] {
                    output
                        .apply(parser.push(Input::Text(part)).unwrap())
                        .unwrap();
                }
                output
                    .apply(parser.finish(Termination::Eos).unwrap())
                    .unwrap();
                output.finish().unwrap();
                let message = output.message();
                let calls = message["tool_calls"].as_array().unwrap();
                assert_eq!(calls.len(), expected_calls.len(), "{text:?} split {split}");
                for ((name, expected_args), call) in expected_calls.iter().zip(calls.iter()) {
                    assert_eq!(call["function"]["name"], *name, "{text:?} split {split}");
                    let args: Value =
                        serde_json::from_str(call["function"]["arguments"].as_str().unwrap())
                            .unwrap();
                    assert_eq!(&args, expected_args, "{text:?} split {split}");
                }
            }
        }

        // Unterminated `<arg_value>` followed by `</tool_call>` and EOS still fails.
        let unterminated = "</think><tool_call>run<arg_key>text</arg_key><arg_value>unfinished</tool_call>";
        for split in unterminated.char_indices().map(|(at, _)| at) {
            let mut parser = ArgumentTagOutput::new(config());
            let pushed = parser
                .push(Input::Text(&unterminated[..split]))
                .and_then(|_| parser.push(Input::Text(&unterminated[split..])));
            assert!(
                pushed.is_err() || parser.finish(Termination::Eos).is_err(),
                "{unterminated:?} split {split}"
            );
        }

        // Strict tool with literal `</tool_call>` succeeds when closed, fails when outer `</tool_call>` is missing at EOS.
        let strict_tools = vec![json!({"type":"function", "function": {
            "name":"strict_run", "strict":true,
            "parameters":{"type":"object", "additionalProperties":false, "required":["text"],
                "properties":{"text":{"type":"string"}}}
        }})];
        let strict_closed =
            "</think><tool_call>strict_run<arg_key>text</arg_key><arg_value>a</tool_call>b</arg_value></tool_call>";
        let mut parser = ArgumentTagOutput::new(OutputConfig {
            tools: strict_tools.clone(),
            ..config()
        });
        let mut output = Accumulator::new("strict-closed".into());
        output
            .apply(parser.push(Input::Text(strict_closed)).unwrap())
            .unwrap();
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        assert_eq!(
            output.message()["tool_calls"][0]["function"]["arguments"],
            r#"{"text":"a</tool_call>b"}"#
        );

        let mut parser = ArgumentTagOutput::new(OutputConfig {
            tools: strict_tools,
            ..config()
        });
        parser
            .push(Input::Text(
                "</think><tool_call>strict_run<arg_key>text</arg_key><arg_value>a</tool_call>b</arg_value>",
            ))
            .unwrap();
        assert!(parser.finish(Termination::Eos).is_err());

        // Single-character streaming handles literal `</tool_call>` inside `<arg_value>`.
        let single_char_case =
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>grep </tool_call> α</arg_value></tool_call>";
        let mut parser = ArgumentTagOutput::new(config());
        let mut output = Accumulator::new("char-by-char".into());
        let mut char_buf = [0u8; 4];
        for ch in single_char_case.chars() {
            let s = ch.encode_utf8(&mut char_buf);
            output.apply(parser.push(Input::Text(s)).unwrap()).unwrap();
        }
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        assert_eq!(
            output.message()["tool_calls"][0]["function"]["arguments"],
            r#"{"text":"grep </tool_call> α"}"#
        );

        // Non-EOS termination omits an incomplete call buffered past an inner `</tool_call>`.
        for cause in [
            Termination::OutputLimit,
            Termination::UserStop,
            Termination::Cancelled,
            Termination::ExecutionError,
        ] {
            let mut parser = ArgumentTagOutput::new(config());
            parser
                .push(Input::Text(
                    "</think><tool_call>run<arg_key>text</arg_key><arg_value>grep </tool_call> cut",
                ))
                .unwrap();
            assert!(parser.finish(cause).unwrap().is_empty(), "{cause:?}");
        }

        // Many literal `</tool_call>` markers inside one `<arg_value>` scan linearly without quadratic reparsing.
        let repeated = "</tool_call>".repeat(40_000);
        let large = format!(
            "</think><tool_call>run<arg_key>text</arg_key><arg_value>{repeated}</arg_value></tool_call>"
        );
        let mut parser = ArgumentTagOutput::new(config());
        let mut output = Accumulator::new("linear-scan".into());
        for chunk in large.as_bytes().chunks(4096) {
            let s = std::str::from_utf8(chunk).unwrap();
            output.apply(parser.push(Input::Text(s)).unwrap()).unwrap();
        }
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        let args: Value = serde_json::from_str(
            output.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(args["text"].as_str().unwrap(), repeated);
    }

    #[test]
    fn local_schema_refs_guide_scalar_and_strict_glm_arguments() {
        let tools = vec![
            json!({
                "type": "function",
                "function": {
                    "name": "run",
                    "parameters": {
                        "$defs": {
                            "Zip": {"type": "string"},
                            "AliasZip": {"$ref": "#/$defs/Zip"},
                            "Count": {"type": "integer"},
                            "Loop": {"$ref": "#/$defs/Loop"}
                        },
                        "type": "object",
                        "properties": {
                            "zip": {"$ref": "#/$defs/Zip"},
                            "alias": {"$ref": "#/$defs/AliasZip"},
                            "count": {"anyOf": [{"$ref": "#/$defs/Count"}, {"type": "null"}]},
                            "loop": {"$ref": "#/$defs/Loop"}
                        }
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "strict_run",
                    "strict": true,
                    "parameters": {
                        "$defs": {
                            "BigInt": {"type": "integer"},
                            "Payload": {
                                "type": "object",
                                "additionalProperties": false,
                                "required": ["text"],
                                "properties": {"text": {"type": "string"}}
                            }
                        },
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["big", "payload"],
                        "properties": {
                            "big": {"$ref": "#/$defs/BigInt"},
                            "payload": {"anyOf": [{"$ref": "#/$defs/Payload"}, {"type": "null"}]}
                        }
                    }
                }
            }),
        ];

        let parsed = ArgumentTags::parse(
            "run<arg_key>zip</arg_key><arg_value>12345</arg_value>\
<arg_key>alias</arg_key><arg_value>true</arg_value>\
<arg_key>count</arg_key><arg_value>42</arg_value>\
<arg_key>loop</arg_key><arg_value>99</arg_value>",
            &tools,
        )
        .unwrap();
        let args: Value = serde_json::from_str(&parsed[0].1).unwrap();
        assert_eq!(
            args,
            json!({"zip": "12345", "alias": "true", "count": 42, "loop": 99})
        );

        let mut parser = ArgumentTagOutput::new(OutputConfig { tools, ..config() });
        let mut output = Accumulator::new("glm-strict-ref".into());
        output
            .apply(
                parser
                    .push(Input::Text(
                        "</think><tool_call>strict_run\
<arg_key>big</arg_key><arg_value>123456789012345678901234567890</arg_value>\
<arg_key>payload</arg_key><arg_value>{\"text\":\"a</arg_value>b</tool_call>c\"}</arg_value>\
</tool_call>",
                    ))
                    .unwrap(),
            )
            .unwrap();
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        assert_eq!(
            output.message()["tool_calls"][0]["function"]["arguments"],
            r#"{"big":123456789012345678901234567890,"payload":{"text":"a</arg_value>b</tool_call>c"}}"#
        );

        // Parameter-order independence: a budget-exhausting parameter placed first does not
        // poison subsequent non-strict, undeclared, or strict parameters.
        let exhaust_branches: Vec<Value> = (0..(crate::output::tagged::MAX_SCHEMA_WORK + 64))
            .map(|_| json!({"type": "string"}))
            .collect();
        let order_tools = vec![
            json!({
                "type": "function",
                "function": {
                    "name": "order_run",
                    "parameters": {
                        "$defs": {
                            "Zip": {"type": "string"},
                            "Count": {"type": "integer"}
                        },
                        "type": "object",
                        "properties": {
                            "exhaust": {"anyOf": exhaust_branches.clone()},
                            "zip": {"$ref": "#/$defs/Zip"},
                            "count": {"anyOf": [{"$ref": "#/$defs/Count"}, {"type": "null"}]}
                        }
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "strict_order_run",
                    "strict": true,
                    "parameters": {
                        "$defs": {
                            "BigInt": {"type": "integer"},
                            "Payload": {
                                "type": "object",
                                "additionalProperties": false,
                                "required": ["text"],
                                "properties": {"text": {"type": "string"}}
                            }
                        },
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["exhaust", "big", "payload"],
                        "properties": {
                            "exhaust": {"anyOf": exhaust_branches},
                            "big": {"$ref": "#/$defs/BigInt"},
                            "payload": {"anyOf": [{"$ref": "#/$defs/Payload"}, {"type": "null"}]}
                        }
                    }
                }
            }),
        ];
        let ordered = ArgumentTags::parse(
            "order_run<arg_key>exhaust</arg_key><arg_value>999</arg_value>\
<arg_key>zip</arg_key><arg_value>12345</arg_value>\
<arg_key>count</arg_key><arg_value>42</arg_value>\
<arg_key>extra</arg_key><arg_value>77</arg_value>",
            &order_tools,
        )
        .unwrap();
        let ordered_args: Value = serde_json::from_str(&ordered[0].1).unwrap();
        assert_eq!(
            ordered_args,
            json!({"exhaust": 999, "zip": "12345", "count": 42, "extra": "77"})
        );

        let mut strict_parser = ArgumentTagOutput::new(OutputConfig {
            tools: order_tools,
            ..config()
        });
        let mut strict_output = Accumulator::new("glm-strict-isolated-budget".into());
        strict_output
            .apply(
                strict_parser
                    .push(Input::Text(
                        "</think><tool_call>strict_order_run\
<arg_key>exhaust</arg_key><arg_value>42</arg_value>\
<arg_key>big</arg_key><arg_value>123456789012345678901234567890</arg_value>\
<arg_key>payload</arg_key><arg_value>{\"text\":\"a</arg_value>b</tool_call>c\"}</arg_value>\
</tool_call>",
                    ))
                    .unwrap(),
            )
            .unwrap();
        strict_output
            .apply(strict_parser.finish(Termination::Eos).unwrap())
            .unwrap();
        strict_output.finish().unwrap();
        assert_eq!(
            strict_output.message()["tool_calls"][0]["function"]["arguments"],
            r#"{"exhaust":42,"big":123456789012345678901234567890,"payload":{"text":"a</arg_value>b</tool_call>c"}}"#
        );
    }

    #[test]
    fn hy_argument_tags_stream_multiple_calls_and_preserve_prose_mentions() {
        type HyOutput = TaggedOutput<HyArgumentTags>;
        let text = "Answer\n<tool_calls:opensource><tool_call:opensource>run<arg_key:opensource>text</arg_key:opensource><arg_value:opensource>hello α </tool_call:opensource> and </tool_calls:opensource></arg_value:opensource><arg_key:opensource>count</arg_key:opensource><arg_value:opensource>7</arg_value:opensource><arg_key:opensource>options</arg_key:opensource><arg_value:opensource>{\"s\":\"</tool_call:opensource>\"}</arg_value:opensource></tool_call:opensource><tool_call:opensource>run</tool_call:opensource></tool_calls:opensource>\ntail";
        let hy_cfg = OutputConfig {
            structured: false,
            start: crate::output::tagged::OutputStart::Content,
            tools: vec![json!({"type":"function", "function": {
                "name":"run",
                "strict": true,
                "parameters":{"type":"object", "properties":{
                    "text":{"type":"string"}, "count":{"type":"integer"}, "enabled":{"type":"boolean"},
                    "items":{"type":"array"}, "options":{"type":"object"}, "empty":{"type":"null"}
                }}
            }})],
        };
        for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
            let mut parser = HyOutput::new(hy_cfg.clone());
            let mut output = Accumulator::new("hy".into());
            output
                .apply(parser.push(Input::Text(&text[..split])).unwrap())
                .unwrap();
            output
                .apply(parser.push(Input::Text(&text[split..])).unwrap())
                .unwrap();
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let message = output.message();
            assert_eq!(message["content"], "Answer\n\ntail", "split {split}");
            let calls = message["tool_calls"].as_array().unwrap();
            assert_eq!(calls.len(), 2, "split {split}");
            assert_eq!(calls[0]["function"]["name"], "run");
            let args: Value = serde_json::from_str(
                calls[0]["function"]["arguments"].as_str().unwrap(),
            )
            .unwrap();
            assert_eq!(
                args,
                json!({"text": "hello α </tool_call:opensource> and </tool_calls:opensource>", "count": 7, "options": {"s": "</tool_call:opensource>"}})
            );
            assert_eq!(calls[1]["function"]["name"], "run");
            assert_eq!(calls[1]["function"]["arguments"], "{}");
        }
        // Prose mentions of the wrapper/call tags (including empty wrappers) remain content.
        for prose in [
            "Use `<tool_calls:opensource>` and `<tool_call:opensource>foo` as examples.",
            "Wrap calls in <tool_calls:opensource></tool_calls:opensource>.",
        ] {
            let mut parser = HyOutput::new(hy_cfg.clone());
            let mut output = Accumulator::new("hy-prose".into());
            for ch in prose.chars() {
                output
                    .apply(parser.push(Input::Text(&ch.to_string())).unwrap())
                    .unwrap();
            }
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            assert_eq!(output.message()["content"], prose);
            assert!(output.message().get("tool_calls").is_none());
        }

        // Bare `<tool_call:opensource>` streams without an outer `<tool_calls:opensource>` wrapper.
        let bare = "Note: <tool_call:opensource>run<arg_key:opensource>count</arg_key:opensource><arg_value:opensource>4</arg_value:opensource></tool_call:opensource>";
        let mut parser = HyOutput::new(hy_cfg.clone());
        let mut output = Accumulator::new("hy-bare".into());
        for ch in bare.chars() {
            output
                .apply(parser.push(Input::Text(&ch.to_string())).unwrap())
                .unwrap();
        }
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        assert_eq!(output.message()["content"], "Note: ");
        assert_eq!(output.message()["tool_calls"][0]["function"]["name"], "run");
        assert_eq!(output.message()["tool_calls"][0]["function"]["arguments"], "{\"count\":4}");

        // Under `OutputStart::ToolBody`, missing `<tool_call:opensource>` fails at EOS rather than recovering.
        let non_strict_tool = json!({"type":"function", "function": {
            "name":"run",
            "parameters":{"type":"object", "properties":{"count":{"type":"integer"}}}
        }});
        let tool_body_cfg = OutputConfig {
            structured: false,
            start: crate::output::tagged::OutputStart::ToolBody,
            tools: vec![non_strict_tool.clone()],
        };
        let mut bad_body = HyOutput::new(tool_body_cfg);
        bad_body
            .push(Input::Text("run<arg_key:opensource>count</arg_key:opensource><arg_value:opensource>4</arg_value:opensource>"))
            .unwrap();
        assert!(bad_body.finish(Termination::Eos).is_err());

        // Unclosed non-strict call with complete arguments recovers at EOS, strict rejects, and OutputLimit omits.
        let unclosed = "<tool_calls:opensource><tool_call:opensource>run<arg_key:opensource>count</arg_key:opensource><arg_value:opensource>9</arg_value:opensource>";
        let non_strict_cfg = OutputConfig {
            structured: false,
            start: crate::output::tagged::OutputStart::Content,
            tools: vec![non_strict_tool],
        };
        let mut eos_ok = HyOutput::new(non_strict_cfg.clone());
        let mut acc = Accumulator::new("hy-eos-ok".into());
        acc.apply(eos_ok.push(Input::Text(unclosed)).unwrap()).unwrap();
        acc.apply(eos_ok.finish(Termination::Eos).unwrap()).unwrap();
        acc.finish().unwrap();
        assert_eq!(acc.message()["tool_calls"][0]["function"]["arguments"], "{\"count\":9}");

        let mut eos_strict = HyOutput::new(hy_cfg);
        eos_strict.push(Input::Text(unclosed)).unwrap();
        assert!(eos_strict.finish(Termination::Eos).is_err());

        let mut limited = HyOutput::new(non_strict_cfg);
        let mut acc_lim = Accumulator::new("hy-limit".into());
        acc_lim.apply(limited.push(Input::Text(unclosed)).unwrap()).unwrap();
        acc_lim.apply(limited.finish(Termination::OutputLimit).unwrap()).unwrap();
        acc_lim.finish().unwrap();
        assert!(acc_lim.message().get("tool_calls").is_none());
    }

    #[test]
    fn hy_starts_call_is_prefix_monotonic_and_scan_value_end_preserves_boundaries() {
        let samples = [
            ("<tool_calls:opensource><tool_call:opensource>run<arg_key:opensource>", true),
            ("<tool_calls:opensource> <tool_call:opensource>run</tool_call:opensource>", true),
            ("<tool_calls:opensource></tool_calls:opensource>", false),
            ("<tool_calls:opensource> prose", false),
            ("<tool_call:opensource>run<arg_key:opensource>", true),
            ("<tool_call:opensource>run</tool_call:opensource>", true),
            ("<tool_call:opensource>run prose", false),
            ("<tool_call:opensource><bad>", false),
        ];
        let mut saw_none = false;
        for (full, expected) in samples {
            assert_eq!(HyArgumentTags::starts_call(full), Some(expected), "{full:?}");
            let opener_len = if full.starts_with(HyArgumentTags::OPEN) {
                HyArgumentTags::OPEN.len()
            } else {
                HY_CALL_OPEN.len()
            };
            let mut prev = None;
            for (split, _) in full.char_indices().chain([(full.len(), '\0')]) {
                if split < opener_len {
                    continue;
                }
                let decision = HyArgumentTags::starts_call(&full[..split]);
                if decision.is_none() {
                    saw_none = true;
                }
                if let Some(earlier) = prev {
                    assert_eq!(
                        decision,
                        Some(earlier),
                        "non-monotonic starts_call on {full:?} at {split}"
                    );
                }
                if decision.is_some() {
                    assert_eq!(decision, Some(expected), "wrong early decision on {full:?} at {split}");
                    prev = decision;
                }
            }
        }
        assert!(saw_none);

        const CLOSE: &str = HY_ARGUMENT_MARKERS[3];
        for tail in [
            "",
            "plain text",
            "αβ</arg_value:opensour",
            "世界</arg_value:opensource>tail",
            "é</arg_value:opensource>",
            "😀<",
            "</arg_value:opensource>",
            "x</arg_value:open",
        ] {
            match HyArgumentTags::scan_value_end(tail) {
                Ok(advance) => {
                    assert!(advance <= tail.len() && tail.is_char_boundary(advance));
                    assert!(tail[..advance].ends_with(CLOSE));
                }
                Err(safe_advance) => {
                    assert!(safe_advance <= tail.len() && tail.is_char_boundary(safe_advance));
                    let held = &tail[safe_advance..];
                    assert!(held.is_empty() || CLOSE.starts_with(held));
                }
            }
        }
    }
}
