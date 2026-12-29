/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! ChatML reasoning delimiters and function/parameter-tag tool calls.

pub use crate::output::tagged::OutputConfig;
use crate::{
    Result,
    output::tagged::{Candidate, RawArguments, TaggedOutput, ToolDialect, strict_nonstring_raw},
};
use serde_json::Value;

pub struct FunctionTags<const WRAPPING_NEWLINES: bool>;
impl<const WRAPPING_NEWLINES: bool> ToolDialect for FunctionTags<WRAPPING_NEWLINES> {
    const NAME: &'static str = "function-tag";
    const TRIM_NEWLINES: bool = WRAPPING_NEWLINES;
    const OPEN: &'static str = "<tool_call>";
    const CLOSE: &'static str = "</tool_call>";
    const FUNCTION: Option<(&'static str, &'static str)> = Some(("<function=", "</function>"));
    const TOOL_ENDS_REASONING: bool = true;
    fn parse(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        parse_tool(body, tools, WRAPPING_NEWLINES, false)
    }
    fn parse_candidate(body: &str, tools: &[Value]) -> Result<Candidate> {
        parse_tool_candidate(body, tools, WRAPPING_NEWLINES, true)
    }
    fn scan_value_end(tail: &str) -> std::result::Result<usize, usize> {
        for (at, _) in tail.match_indices('<') {
            let suffix = &tail[at..];
            if let Some(rest) = parameter_end(suffix) {
                return Ok(at + suffix.len() - rest.len());
            }
            if parameter_start(suffix).is_some() || suffix.starts_with("</function>") {
                return Ok(at);
            }
            if possible_parameter_end(suffix)
                || possible_parameter_start(suffix)
                || "</function>".starts_with(suffix)
            {
                return Err(at);
            }
        }
        Err(tail.len())
    }
    fn parse_eos(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        parse_tool(body, tools, WRAPPING_NEWLINES, true)
    }
    fn starts_call(text: &str) -> Option<bool> {
        // Calls continue with `<function=NAME>` and a parameter or closing tag; quoted
        // or inline tags followed by prose remain text.
        let text = text.strip_prefix(Self::OPEN).map_or(text, str::trim_start);
        let Some(header) = text.strip_prefix("<function=") else {
            return if "<function=".starts_with(text) {
                None
            } else {
                Some(false)
            };
        };
        let end = header.find(|c: char| c == '>' || c == '<' || c.is_whitespace())?;
        if end == 0 {
            return Some(false);
        }
        let Some(body) = header[end..].strip_prefix('>') else {
            return Some(false);
        };
        let body = body.trim_start();
        if body.is_empty() {
            return None;
        }
        if parameter_start(body).is_some() || body.starts_with("</function>") {
            Some(true)
        } else if possible_parameter_start(body) || "</function>".starts_with(body) {
            None
        } else {
            Some(false)
        }
    }
}

/// Whether incomplete `text` can still become a parameter opener accepted by
/// `parameter_start`.
fn possible_parameter_start(text: &str) -> bool {
    let Some(text) = text.strip_prefix('<') else {
        return false;
    };
    let text = text.trim_start();
    if "parameter".starts_with(text) {
        return true;
    }
    let Some(text) = text.strip_prefix("parameter") else {
        return false;
    };
    let text = text.trim_start();
    text.is_empty() || text.starts_with('=')
}

fn possible_parameter_end(text: &str) -> bool {
    let Some(text) = text.strip_prefix('<') else {
        return false;
    };
    let text = text.trim_start();
    if text.is_empty() {
        return true;
    }
    let Some(text) = text.strip_prefix('/') else {
        return false;
    };
    let text = text.trim_start();
    if "parameter".starts_with(text) {
        return true;
    }
    let Some(text) = text.strip_prefix("parameter") else {
        return false;
    };
    text.trim_start().is_empty()
}

pub type ChatMlOutput = TaggedOutput<FunctionTags<true>>;
pub type CompactChatMlOutput = TaggedOutput<FunctionTags<false>>;

fn parse_tool(
    body: &str,
    tools: &[Value],
    wrapped_parameters: bool,
    allow_unclosed_function: bool,
) -> Result<Vec<(String, String)>> {
    match parse_tool_candidate(body, tools, wrapped_parameters, allow_unclosed_function)? {
        Candidate::Complete(calls) => Ok(calls),
        Candidate::InJsonString => Err("incomplete JSON parameter".into()),
        Candidate::IncompleteValue => Err("unterminated tool parameter value".into()),
    }
}

fn parse_tool_candidate(
    body: &str,
    tools: &[Value],
    wrapped_parameters: bool,
    allow_unclosed_function: bool,
) -> Result<Candidate> {
    let body = body
        .trim()
        .strip_prefix("<function=")
        .ok_or("tool call requires a function tag")?;
    let (name, mut rest) = body.split_once('>').ok_or("unterminated function name")?;
    if name.is_empty() {
        return Err("tool function name is empty".into());
    }
    let (name, function) = crate::output::resolve_tool(tools, name);
    let strict = function.is_some_and(|f| f["strict"].as_bool() == Some(true));
    let parameters = function.and_then(|function| function.get("parameters"));
    let mut work = crate::output::tagged::SchemaWork::new(parameters);
    let mut arguments = RawArguments::new();
    loop {
        rest = rest.trim_start();
        if let Some(tail) = rest.strip_prefix("</function>") {
            if !tail.trim().is_empty() {
                return Err("unexpected content after tool function".into());
            }
            break;
        }
        if allow_unclosed_function && !strict && !arguments.is_empty() && rest.is_empty() {
            break;
        }
        let (parameter, tail) =
            parameter_start(rest).ok_or("tool function requires parameter or closing tag")?;
        if parameter.is_empty() || arguments.contains_key(parameter) {
            return Err("tool parameter names must be nonempty and unique".into());
        }
        work.reset_budget();
        let schema =
            parameters.and_then(|p| super::tagged::lookup_property(p, parameter, &mut work));
        let Ok(container) =
            super::tagged::container_parameter(tail, schema.filter(|_| strict), &mut work)
        else {
            return Ok(Candidate::InJsonString);
        };
        if let Some((value, remaining)) = container
            && let Some(next) = parameter_end(remaining).or_else(|| {
                (remaining.starts_with("</function>") || parameter_start(remaining).is_some())
                    .then_some(remaining)
            })
        {
            arguments.insert(parameter.into(), value);
            rest = next;
            continue;
        }
        let Some((end, consumed)) = tail.match_indices('<').find_map(|(at, _)| {
            let suffix = &tail[at..];
            if let Some(rest) = parameter_end(suffix) {
                Some((at, suffix.len() - rest.len()))
            } else if parameter_start(suffix).is_some() || suffix.starts_with("</function>") {
                Some((at, 0))
            } else {
                None
            }
        }) else {
            return Ok(Candidate::IncompleteValue);
        };
        let (value, tail) = (&tail[..end], &tail[end + consumed..]);
        let value = if wrapped_parameters {
            let value = value.strip_prefix('\n').unwrap_or(value);
            value.strip_suffix('\n').unwrap_or(value)
        } else {
            value
        };
        if let Some(raw_json) = strict_nonstring_raw(value, schema.filter(|_| strict), &mut work) {
            arguments.insert(parameter.into(), raw_json);
        } else {
            arguments.insert_value(
                parameter.into(),
                &parameter_value(value, schema, &mut work)?,
            )?;
        }
        rest = tail;
    }
    Ok(Candidate::Complete(vec![(
        name.into(),
        arguments.to_json_string()?,
    )]))
}

fn parameter_start(text: &str) -> Option<(&str, &str)> {
    text.strip_prefix('<')?
        .trim_start()
        .strip_prefix("parameter")?
        .trim_start()
        .strip_prefix('=')?
        .trim_start()
        .split_once('>')
}

fn parameter_end(text: &str) -> Option<&str> {
    text.strip_prefix('<')?
        .trim_start()
        .strip_prefix('/')?
        .trim_start()
        .strip_prefix("parameter")?
        .trim_start()
        .strip_prefix('>')
}

pub(super) fn scalar_parameter_value_with_mask(raw: &str, mask: u8) -> Value {
    use super::tagged::TypeMask;

    let parsed = serde_json::from_str::<Value>(raw);
    if mask == TypeMask::ALL {
        return parsed.unwrap_or_else(|_| Value::String(raw.into()));
    }
    let mut value = None;
    for kind in [
        TypeMask::NULL,
        TypeMask::INT,
        TypeMask::NUM,
        TypeMask::BOOL,
        TypeMask::OBJ,
        TypeMask::ARR,
        TypeMask::STR,
    ] {
        if mask & kind == 0 {
            continue;
        }
        value = match kind {
            TypeMask::NULL if raw.eq_ignore_ascii_case("null") => Some(Value::Null),
            TypeMask::INT => integer_value(raw).or_else(|| {
                parsed
                    .as_ref()
                    .ok()
                    .filter(|v| v.as_number().is_some_and(super::tagged::is_json_integer))
                    .cloned()
            }),
            TypeMask::NUM => parsed
                .as_ref()
                .ok()
                .filter(|value| value.is_number())
                .cloned()
                .or_else(|| integer_value(raw))
                .or_else(|| {
                    raw.trim()
                        .parse::<f64>()
                        .ok()
                        .and_then(serde_json::Number::from_f64)
                        .map(Value::Number)
                }),
            TypeMask::BOOL => match raw.trim().to_ascii_lowercase().as_str() {
                "true" | "1" => Some(Value::Bool(true)),
                "false" | "0" => Some(Value::Bool(false)),
                _ => None,
            },
            TypeMask::OBJ => parsed.as_ref().ok().filter(|v| v.is_object()).cloned(),
            TypeMask::ARR => parsed.as_ref().ok().filter(|v| v.is_array()).cloned(),
            TypeMask::STR => Some(Value::String(raw.into())),
            _ => None,
        };
        if value.is_some() {
            break;
        }
    }
    // Tool schemas guide tag-to-JSON conversion; non-strict calls retain invalid values.
    value
        .or_else(|| parsed.ok())
        .unwrap_or_else(|| Value::String(raw.into()))
}

pub(super) fn scalar_parameter_value<'a>(
    raw: &str,
    schema: Option<&'a Value>,
    work: &mut super::tagged::SchemaWork<'a>,
) -> Value {
    scalar_parameter_value_with_mask(raw, work.optional_type_mask(schema))
}

pub(super) fn parameter_value<'a>(
    raw: &str,
    schema: Option<&'a Value>,
    work: &mut super::tagged::SchemaWork<'a>,
) -> Result<Value> {
    let mut value = scalar_parameter_value(raw, schema, work);
    if let Some(schema) = schema {
        coerce_nested(&mut value, schema, 0, work);
    }
    Ok(value)
}

fn coerce_object<'a>(
    fields: &mut serde_json::Map<String, Value>,
    container: &'a Value,
    depth: usize,
    work: &mut super::tagged::SchemaWork<'a>,
) {
    if work.is_exhausted() || depth >= super::tagged::MAX_SCHEMA_DEPTH {
        return;
    }
    for (key, child) in fields {
        if work.is_exhausted() {
            return;
        }
        if let Some(property) = super::tagged::lookup_property(container, key, work) {
            coerce_nested(child, property, depth + 1, work);
        }
    }
}

fn coerce_array<'a>(
    items: &mut [Value],
    container: &'a Value,
    depth: usize,
    work: &mut super::tagged::SchemaWork<'a>,
) {
    use super::tagged::TypeMask;

    if work.is_exhausted() || depth >= super::tagged::MAX_SCHEMA_DEPTH {
        return;
    }
    let layout = super::tagged::array_item_layout(container, work);
    let mut fallback_mask = None;
    let mut fallback_obj = None;
    let mut fallback_arr = None;
    for (index, child) in items.iter_mut().enumerate() {
        if work.is_exhausted() {
            return;
        }
        if index < layout.tuple_len {
            if let Some(child_schema) = super::tagged::lookup_array_item(container, index, work) {
                coerce_nested(child, child_schema, depth + 1, work);
            }
        } else if let Some(child_schema) = layout.fallback {
            if let Value::String(text) = child {
                let mask =
                    *fallback_mask.get_or_insert_with(|| work.schema_type_mask(child_schema));
                if mask & TypeMask::STR != 0 {
                    continue;
                }
                *child = scalar_parameter_value_with_mask(text, mask);
            }
            match child {
                Value::Object(fields) if !fields.is_empty() => {
                    let obj_schema = *fallback_obj.get_or_insert_with(|| {
                        super::tagged::unwrap_unique_union(child_schema, TypeMask::OBJ, work)
                    });
                    coerce_object(fields, obj_schema, depth + 1, work);
                }
                Value::Array(sub_items) if !sub_items.is_empty() => {
                    let arr_schema = *fallback_arr.get_or_insert_with(|| {
                        super::tagged::unwrap_unique_union(child_schema, TypeMask::ARR, work)
                    });
                    coerce_array(sub_items, arr_schema, depth + 1, work);
                }
                _ => {}
            }
        }
    }
}

fn coerce_nested<'a>(
    value: &mut Value,
    schema: &'a Value,
    depth: usize,
    work: &mut super::tagged::SchemaWork<'a>,
) {
    use super::tagged::TypeMask;

    if work.is_exhausted() || depth >= super::tagged::MAX_SCHEMA_DEPTH {
        return;
    }
    match value {
        Value::Object(fields) if !fields.is_empty() => {
            let container = super::tagged::unwrap_unique_union(schema, TypeMask::OBJ, work);
            coerce_object(fields, container, depth, work);
        }
        Value::Array(items) if !items.is_empty() => {
            let container = super::tagged::unwrap_unique_union(schema, TypeMask::ARR, work);
            coerce_array(items, container, depth, work);
        }
        Value::String(text) => {
            // Inside an already-parsed JSON container, keep quoted strings when
            // the subschema is unconstrained or allows strings; only coerce
            // strings for schemas that require a non-string JSON type.
            let mask = work.schema_type_mask(schema);
            if mask & TypeMask::STR == 0 {
                *value = scalar_parameter_value_with_mask(text, mask);
                if value.is_object() || value.is_array() {
                    coerce_nested(value, schema, depth + 1, work);
                }
            }
        }
        _ => {}
    }
}

fn integer_value(raw: &str) -> Option<Value> {
    let raw = raw.trim();
    raw.parse::<i64>()
        .ok()
        .map(Value::from)
        .or_else(|| raw.parse::<u64>().ok().map(Value::from))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::{Input, ModelOutput, Termination};
    use crate::server::output::Accumulator;
    use serde_json::json;
    struct Harness {
        parser: ChatMlOutput,
        output: Accumulator,
    }
    impl Harness {
        fn new(config: OutputConfig, id: String) -> Self {
            Self {
                parser: ChatMlOutput::new(config),
                output: Accumulator::new(id),
            }
        }
        fn push(&mut self, text: &str) -> Result<Vec<Value>> {
            self.output.apply(self.parser.push(Input::Text(text))?)
        }
        fn finish(&mut self) -> Result<Vec<Value>> {
            let result = self.output.apply(self.parser.finish(Termination::Eos)?)?;
            self.output.finish()?;
            Ok(result)
        }
        fn message(&self) -> Value {
            self.output.message()
        }
        fn has_tools(&self) -> bool {
            self.output.has_tools()
        }
    }

    fn config() -> OutputConfig {
        OutputConfig {
            structured: false,
            start: crate::output::tagged::OutputStart::Reasoning,
            tools: vec![
                json!({"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"city":{"type":"string"},"n":{"type":"integer"},"data":{"type":"object"}}}}}),
            ],
        }
    }
    fn sample() -> &'static str {
        "café 世界\n</think>\n\nSearching.\n\n<tool_call>\n<function=lookup>\n<parameter=city>\n Paris \n</parameter>\n<parameter=n>\n3\n</parameter>\n<parameter=data>\n{\"flag\":true,\"nothing\":null}\n</parameter>\n</function>\n</tool_call>"
    }
    #[test]
    fn every_utf8_split_preserves_reasoning_tools_and_parameter_types() {
        let mut whole = Harness::new(config(), "x".into());
        whole.push(sample()).unwrap();
        whole.finish().unwrap();
        let expected = whole.message();
        assert_eq!(expected["reasoning_content"], "café 世界");
        assert_eq!(expected["content"], "Searching.");
        let args: Value = serde_json::from_str(
            expected["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            args,
            json!({"city":" Paris ","n":3,"data":{"flag":true,"nothing":null}})
        );
        for split in sample().char_indices().map(|(at, _)| at) {
            let mut parser = Harness::new(config(), "x".into());
            parser.push(&sample()[..split]).unwrap();
            parser.push(&sample()[split..]).unwrap();
            parser.finish().unwrap();
            assert_eq!(parser.message(), expected, "split {split}");
        }
        let mut parser = Harness::new(config(), "x".into());
        for ch in sample().chars() {
            parser.push(&ch.to_string()).unwrap();
        }
        parser.finish().unwrap();
        assert_eq!(parser.message(), expected);
    }
    #[test]
    fn incomplete_empty_and_duplicate_calls_fail() {
        let mut parser = Harness::new(
            OutputConfig {
                structured: false,
                start: crate::output::tagged::OutputStart::Content,
                ..config()
            },
            "x".into(),
        );
        parser.push("<tool_call><function=lookup>").unwrap();
        assert!(parser.finish().is_err());
        assert!(parse_tool("<function=></function>", &config().tools, true, false).is_err());
        assert!(
            parse_tool(
                "<function=lookup><parameter=n>1</parameter><parameter=n>2</parameter></function>",
                &config().tools,
                true,
                false,
            )
            .is_err()
        );
    }

    #[test]
    fn qwen_function_boundaries_match_vllm_recovery_cases_at_every_split() {
        for text in [
            "<function=lookup><parameter=city>Paris</parameter></function>",
            "<tool_call><function=lookup><parameter=city>Paris</function></tool_call>",
            "<tool_call><function=lookup><parameter=city>Paris<parameter=n>3</function></tool_call>",
            "<tool_call><function=lookup>< parameter = city>Paris< / parameter ></function></tool_call>",
            "<tool_call><function=lookup><parameter=city>Paris</parameter></function><tool_call><function=lookup><parameter=city>Paris</parameter></function></tool_call>",
        ] {
            for split in text.char_indices().map(|(index, _)| index) {
                let mut parser = Harness::new(
                    OutputConfig {
                        start: crate::output::tagged::OutputStart::Content,
                        ..config()
                    },
                    "quirk".into(),
                );
                parser.push(&text[..split]).unwrap();
                parser.push(&text[split..]).unwrap();
                parser.finish().unwrap();
                let message = parser.message();
                let calls = message["tool_calls"].as_array().unwrap();
                assert_eq!(
                    calls.len(),
                    text.matches("<function=").count(),
                    "{text} at {split}"
                );
                for call in calls {
                    let args: Value =
                        serde_json::from_str(call["function"]["arguments"].as_str().unwrap())
                            .unwrap();
                    assert_eq!(args["city"], "Paris");
                    if text.contains("<parameter=n>") {
                        assert_eq!(args["n"], 3);
                    }
                }
            }
        }
    }

    #[test]
    fn qwen_tools_end_reasoning_and_duplicate_think_markers_do_not_leak() {
        for text in [
            "<think>Look up Paris.<tool_call><function=lookup><parameter=city>Paris</parameter></function></tool_call>",
            "Look up Paris.</think></think><tool_call><function=lookup><parameter=city>Paris</parameter></function></tool_call>",
        ] {
            for split in text.char_indices().map(|(index, _)| index) {
                let mut parser = Harness::new(config(), "implicit".into());
                parser.push(&text[..split]).unwrap();
                parser.push(&text[split..]).unwrap();
                parser.finish().unwrap();
                let message = parser.message();
                assert_eq!(
                    message["reasoning_content"], "Look up Paris.",
                    "{text} at {split}"
                );
                assert!(message["content"].is_null() || message["content"] == "");
                assert_eq!(message["tool_calls"].as_array().unwrap().len(), 1);
            }
        }
    }

    #[test]
    fn qwen_parameter_conversion_prioritizes_types_and_preserves_invalid_values() {
        for (raw, schema, expected) in [
            (
                "3",
                json!({"anyOf":[{"type":"string"},{"type":"integer"}]}),
                json!(3),
            ),
            ("null", json!({"type":["string","null"]}), Value::Null),
            ("TRUE", json!({"type":"boolean"}), json!(true)),
            ("1", json!({"type":"boolean"}), json!(true)),
            ("0003", json!({"type":"integer"}), json!(3)),
            ("wrong", json!({"type":"integer"}), json!("wrong")),
            ("inf", json!({"type":"number"}), json!("inf")),
            ("3", json!({"enum":[1,2,3]}), json!(3)),
            (
                "  exact \\n",
                json!({"type":"string"}),
                json!("  exact \\n"),
            ),
            (
                r#"{"count":"3"}"#,
                json!({"type":"object","properties":{"count":{"type":"integer"}}}),
                json!({"count":3}),
            ),
            ("25000", json!({"type":"number"}), json!(25000)),
            ("1.5", json!({"type":"number"}), json!(1.5)),
            ("2.0", json!({"type":"number"}), json!(2.0)),
            ("1e3", json!({"type":"number"}), json!(1000.0)),
            ("0003", json!({"type":"number"}), json!(3)),
            (
                r#"{"n":25000}"#,
                json!({"type":"object","properties":{"n":{"type":"number"}}}),
                json!({"n":25000}),
            ),
            (
                r#"[1,2.5]"#,
                json!({"type":"array","items":{"type":"number"}}),
                json!([1, 2.5]),
            ),
        ] {
            let mut work = crate::output::tagged::SchemaWork::new(Some(&schema));
            assert_eq!(
                parameter_value(raw, Some(&schema), &mut work).unwrap(),
                expected,
                "{raw} / {schema}"
            );
        }
    }

    #[test]
    fn integral_number_arguments_serialize_without_fraction() {
        let mut parser = Harness::new(
            OutputConfig {
                structured: false,
                start: crate::output::tagged::OutputStart::Content,
                tools: vec![
                    json!({"type":"function","function":{"name":"shell","parameters":{"type":"object","properties":{"command":{"type":"string"},"yield_time_ms":{"type":"number"}}}}}),
                ],
            },
            "number".into(),
        );
        parser
            .push("<tool_call>\n<function=shell>\n<parameter=command>\nsleep 25\n</parameter>\n<parameter=yield_time_ms>\n25000\n</parameter>\n</function>\n</tool_call>")
            .unwrap();
        parser.finish().unwrap();
        let arguments = parser.message()["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .unwrap()
            .to_owned();
        assert!(
            arguments.contains(r#""yield_time_ms":25000"#),
            "{arguments}"
        );
        assert!(!arguments.contains("25000.0"), "{arguments}");
    }

    #[test]
    fn compact_envelopes_preserve_newlines_and_indentation() {
        let text = "\nreason\n</think>\n\nContent\n<tool_call><function=lookup><parameter=city>\n    café\n\n</parameter></function></tool_call>";
        for split in text.char_indices().map(|(at, _)| at) {
            let mut parser = CompactChatMlOutput::new(config());
            let mut output = Accumulator::new("compact".into());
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
            assert_eq!(message["reasoning_content"], "\nreason\n", "split {split}");
            assert_eq!(message["content"], "\n\nContent\n", "split {split}");
            let args: Value = serde_json::from_str(
                message["tool_calls"][0]["function"]["arguments"]
                    .as_str()
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(args["city"], "\n    café\n\n", "split {split}");
        }
    }
    #[test]
    fn prose_tool_tag_mentions_remain_text_with_registered_tools() {
        let call = "<tool_call>\n<function=lookup>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
        for (start, text, reasoning, content, calls) in [
            (
                crate::output::tagged::OutputStart::Content,
                "The parser chokes on a literal `<tool_call>` tag in normal text. END".to_owned(),
                None,
                "The parser chokes on a literal `<tool_call>` tag in normal text. END",
                0,
            ),
            (
                crate::output::tagged::OutputStart::Content,
                "Write `<function=lookup>` or <tool_call>\nliterally, or `<tool_call><function=shell>` inline.".to_owned(),
                None,
                "Write `<function=lookup>` or <tool_call>\nliterally, or `<tool_call><function=shell>` inline.",
                0,
            ),
            (
                crate::output::tagged::OutputStart::Content,
                format!("Quote `<tool_call>` first.\n\n{call}"),
                None,
                "Quote `<tool_call>` first.",
                1,
            ),
            (
                crate::output::tagged::OutputStart::Reasoning,
                format!("Mention `<tool_call>` here.\n</think>\n\nThen `<function=x>`.\n\n{call}"),
                Some("Mention `<tool_call>` here."),
                "Then `<function=x>`.",
                1,
            ),
        ] {
            for split in text.char_indices().map(|(at, _)| at) {
                let mut parser = Harness::new(OutputConfig { start, ..config() }, "x".into());
                parser.push(&text[..split]).unwrap();
                parser.push(&text[split..]).unwrap();
                parser.finish().unwrap();
                let message = parser.message();
                assert_eq!(message["content"], content, "{text:?} at {split}");
                assert_eq!(
                    message.get("reasoning_content").and_then(Value::as_str),
                    reasoning,
                    "{text:?} at {split}"
                );
                assert_eq!(
                    message["tool_calls"].as_array().map_or(0, Vec::len),
                    calls,
                    "{text:?} at {split}"
                );
            }
        }
    }
    #[test]
    fn parameterized_tag_after_function_mention_remains_prose() {
        let prose = "Use <function=weather> <parameterized> literally.";
        for split in prose.char_indices().map(|(at, _)| at).chain([prose.len()]) {
            let mut parser = Harness::new(
                OutputConfig {
                    start: crate::output::tagged::OutputStart::Content,
                    ..config()
                },
                "prose".into(),
            );
            parser.push(&prose[..split]).unwrap();
            parser.push(&prose[split..]).unwrap();
            parser.finish().unwrap();
            assert_eq!(parser.message()["content"], prose, "split {split}");
            assert!(!parser.has_tools(), "split {split}");
        }

        let call = "<function=lookup> <parameter=city>Paris</parameter></function>";
        let mut parser = Harness::new(
            OutputConfig {
                start: crate::output::tagged::OutputStart::Content,
                ..config()
            },
            "call".into(),
        );
        parser.push(call).unwrap();
        parser.finish().unwrap();
        let arguments: Value = serde_json::from_str(
            parser.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(arguments, json!({"city":"Paris"}));
    }
    #[test]
    fn qwen_call_detection_keeps_unknown_prefixes_distinct_from_prose() {
        type Dialect = FunctionTags<true>;
        for (text, expected) in [
            ("<function=>", Some(false)),
            ("<function=weather extra>", Some(false)),
            ("<function=weather> <parameter name=q>", Some(false)),
            ("<function=weather> <parameterized>", Some(false)),
            ("<function=weather> <3", Some(false)),
            ("<tool_call><3", Some(false)),
            ("<function=weather> <param", None),
            ("<function=weather> <parameter=q", None),
            ("<function=weather> <parameter=bad literally.", None),
            ("<function=weather> <parameter=q>", Some(true)),
            ("<function=weather> < parameter =q>", Some(true)),
            ("<function=weather> </function>", Some(true)),
        ] {
            assert_eq!(
                <Dialect as ToolDialect>::starts_call(text),
                expected,
                "{text}"
            );
        }

        for prose in [
            "<function=>",
            "<function=weather extra>",
            "<function=weather> <parameter name=q>",
            "<function=weather> <parameterized>",
            "<function=weather> <3",
            "<tool_call><3",
        ] {
            let mut parser = ChatMlOutput::new(OutputConfig {
                start: crate::output::tagged::OutputStart::Content,
                ..config()
            });
            let mut events = parser.push(Input::Text(prose)).unwrap();
            events.extend(parser.finish(Termination::OutputLimit).unwrap());
            assert_eq!(events, [crate::output::Event::Content(prose.into())]);
        }

        for partial in [
            "<function=lookup>",
            "<tool_call>",
            "<function=lookup><param",
            "<function=lookup><parameter=q",
            "<function=lookup><parameter=bad literally.",
            "<function=lookup><parameter=city>Paris",
        ] {
            let make = || {
                ChatMlOutput::new(OutputConfig {
                    start: crate::output::tagged::OutputStart::Content,
                    ..config()
                })
            };
            let mut parser = make();
            assert!(parser.push(Input::Text(partial)).unwrap().is_empty());
            assert!(parser.finish(Termination::OutputLimit).unwrap().is_empty());

            let mut parser = make();
            assert!(parser.push(Input::Text(partial)).unwrap().is_empty());
            assert!(parser.finish(Termination::Eos).is_err());
        }
    }
    #[test]
    fn compact_calls_directly_after_text_still_parse() {
        let text = "Checking.<tool_call><function=lookup><parameter=city>Paris</parameter></function></tool_call>";
        for split in text.char_indices().map(|(at, _)| at) {
            let mut parser = CompactChatMlOutput::new(OutputConfig {
                start: crate::output::tagged::OutputStart::Content,
                ..config()
            });
            let mut output = Accumulator::new("compact".into());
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
            assert_eq!(message["content"], "Checking.", "split {split}");
            assert_eq!(message["tool_calls"][0]["function"]["name"], "lookup");
        }
    }
    #[test]
    fn tag_like_text_is_preserved_without_registered_tools() {
        let mut parser = Harness::new(
            OutputConfig {
                structured: false,
                start: crate::output::tagged::OutputStart::Content,
                tools: vec![],
            },
            "x".into(),
        );
        parser.push("Use <tool_call> as an example.\n").unwrap();
        parser.finish().unwrap();
        assert_eq!(
            parser.message()["content"],
            "Use <tool_call> as an example.\n"
        );
    }
    #[test]
    fn canonical_checkpoint_template_tool_record_preserves_nested_arguments() {
        let fixture: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/frontend/qwen38.json"
        )))
        .unwrap();
        let case = fixture["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["name"] == "tool_calls")
            .unwrap();
        let rendered = case["rendered"].as_str().unwrap();
        let assistant = rendered.rsplit_once("<|im_start|>assistant\n").unwrap().1;
        let end = assistant.find("</tool_call>").unwrap() + "</tool_call>".len();
        let mut parser = Harness::new(
            OutputConfig {
                start: crate::output::tagged::OutputStart::Content,
                tools: case["options"]["tools"].as_array().unwrap().clone(),
                structured: false,
            },
            "canonical".into(),
        );
        for character in assistant[..end].chars() {
            parser.push(&character.to_string()).unwrap();
        }
        parser.finish().unwrap();
        let message = parser.message();
        assert_eq!(message["reasoning_content"], "Need two sources.");
        let arguments: Value = serde_json::from_str(
            message["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        let expected = &case["messages"]
            .as_array()
            .unwrap()
            .iter()
            .find(|message| message.get("tool_calls").is_some())
            .unwrap()["tool_calls"][0]["function"]["arguments"];
        assert_eq!(&arguments, expected);
    }
    #[test]
    fn structured_content_preserves_literal_reasoning_and_tool_tags() {
        let text = r#"{"literal":"<think>café 世界</think><tool_call><function=lookup></function></tool_call>"}"#;
        for split in text.char_indices().map(|(index, _)| index) {
            let mut parser = Harness::new(
                OutputConfig {
                    structured: true,
                    start: crate::output::tagged::OutputStart::Content,
                    ..config()
                },
                "json".into(),
            );
            parser.push(&text[..split]).unwrap();
            parser.push(&text[split..]).unwrap();
            parser.finish().unwrap();
            assert_eq!(parser.message()["content"], text);
            assert!(parser.message().get("reasoning_content").is_none());
            assert!(!parser.has_tools());
        }
    }
    #[test]
    fn structured_answers_follow_reasoning_and_tools_without_parsing_literal_tags() {
        let answer = r#"{"literal":"<think>世界</think><tool_call>literal</tool_call>"}"#;
        let text = format!(
            "Check sources.</think>\n\n<tool_call><function=lookup><parameter=query>alpha</parameter></function></tool_call>\n{answer}"
        );
        for split in text.char_indices().map(|(index, _)| index) {
            let mut parser = Harness::new(
                OutputConfig {
                    structured: true,
                    start: crate::output::tagged::OutputStart::Reasoning,
                    ..config()
                },
                "structured".into(),
            );
            parser.push(&text[..split]).unwrap();
            parser.push(&text[split..]).unwrap();
            parser.finish().unwrap();
            let message = parser.message();
            assert_eq!(message["reasoning_content"], "Check sources.");
            assert_eq!(message["content"].as_str().unwrap().trim(), answer);
            assert_eq!(message["tool_calls"].as_array().unwrap().len(), 1);
            assert_eq!(message["tool_calls"][0]["function"]["name"], "lookup");
        }
    }
    #[test]
    fn terminal_cause_preserves_incomplete_call_errors_and_never_fabricates_calls() {
        for cause in [Termination::Eos, Termination::OutputLimit] {
            let mut parser = ChatMlOutput::new(OutputConfig {
                start: crate::output::tagged::OutputStart::Content,
                ..config()
            });
            assert!(
                parser
                    .push(Input::Text("<tool_call><function=lookup>"))
                    .unwrap()
                    .is_empty()
            );
            if cause == Termination::Eos {
                assert!(parser.finish(cause).is_err());
            } else {
                assert!(parser.finish(cause).unwrap().is_empty());
            }
        }
        for cause in [
            Termination::Cancelled,
            Termination::ExecutionError,
            Termination::UserStop,
        ] {
            let mut parser = ChatMlOutput::new(OutputConfig {
                start: crate::output::tagged::OutputStart::Content,
                ..config()
            });
            parser
                .push(Input::Text("<tool_call><function=lookup>"))
                .unwrap();
            assert!(parser.finish(cause).unwrap().is_empty());
        }
    }

    #[test]
    fn unclosed_function_tags_recover_complete_parameters_at_eos_or_tool_close() {
        let cases: &[(&str, crate::output::tagged::OutputStart, Option<&str>, Option<&str>, &[(&str, Value)])] = &[
            (
                "<tool_call>\n<function=lookup>\n<parameter=city>\nParis\n</parameter>\n",
                crate::output::tagged::OutputStart::Content,
                None,
                None,
                &[("lookup", json!({"city":"Paris"}))],
            ),
            (
                "<tool_call><function=lookup><parameter=city>Paris<parameter=n>3</parameter>",
                crate::output::tagged::OutputStart::Content,
                None,
                None,
                &[("lookup", json!({"city":"Paris","n":3}))],
            ),
            (
                "<tool_call><function=lookup><parameter=city></parameter>",
                crate::output::tagged::OutputStart::Content,
                None,
                None,
                &[("lookup", json!({"city":""}))],
            ),
            (
                "<function=lookup><parameter=city>Paris</parameter>",
                crate::output::tagged::OutputStart::Content,
                None,
                None,
                &[("lookup", json!({"city":"Paris"}))],
            ),
            (
                "<tool_call><function=lookup><parameter=city>Paris</parameter></tool_call>Done.",
                crate::output::tagged::OutputStart::Content,
                None,
                Some("Done."),
                &[("lookup", json!({"city":"Paris"}))],
            ),
            (
                "<tool_call><function=lookup><parameter=city>Paris</parameter></tool_call></tool_call>",
                crate::output::tagged::OutputStart::Content,
                None,
                Some("</tool_call>"),
                &[("lookup", json!({"city":"Paris"}))],
            ),
            (
                "<tool_call><function=lookup><parameter=city>Paris</parameter></tool_call><tool_call><function=lookup><parameter=city>Lyon</parameter></tool_call>",
                crate::output::tagged::OutputStart::Content,
                None,
                None,
                &[
                    ("lookup", json!({"city":"Paris"})),
                    ("lookup", json!({"city":"Lyon"})),
                ],
            ),
            (
                "Plan.<tool_call><function=lookup><parameter=city>Paris</parameter>",
                crate::output::tagged::OutputStart::Reasoning,
                Some("Plan."),
                None,
                &[("lookup", json!({"city":"Paris"}))],
            ),
            (
                "<tool_call><function=lookup><parameter=city>Paris</parameter></function>\n<tool_call><function=lookup><parameter=city>Lyon</parameter>",
                crate::output::tagged::OutputStart::Content,
                None,
                None,
                &[
                    ("lookup", json!({"city":"Paris"})),
                    ("lookup", json!({"city":"Lyon"})),
                ],
            ),
        ];
        for &(text, start, reasoning, content, expected_calls) in cases {
            for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
                let mut parser = Harness::new(OutputConfig { start, ..config() }, "eos".into());
                parser.push(&text[..split]).unwrap();
                parser.push(&text[split..]).unwrap();
                parser.finish().unwrap();
                let message = parser.message();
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
                for ((name, expected_args), call) in expected_calls.iter().zip(calls.iter()) {
                    assert_eq!(call["function"]["name"], *name, "{text:?} split {split}");
                    let args: Value =
                        serde_json::from_str(call["function"]["arguments"].as_str().unwrap())
                            .unwrap();
                    assert_eq!(&args, expected_args, "{text:?} split {split}");
                }
            }
        }
        // Compact dialect preserves wrapping newlines verbatim on EOS recovery too.
        let compact = "<tool_call><function=lookup><parameter=city>\n  café\n</parameter>\n";
        for split in compact.char_indices().map(|(at, _)| at) {
            let mut parser = CompactChatMlOutput::new(OutputConfig {
                start: crate::output::tagged::OutputStart::Content,
                ..config()
            });
            let mut output = Accumulator::new("compact-eos".into());
            for part in [&compact[..split], &compact[split..]] {
                output
                    .apply(parser.push(Input::Text(part)).unwrap())
                    .unwrap();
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
            assert_eq!(args, json!({"city":"\n  café\n"}), "split {split}");
        }
    }

    #[test]
    fn unclosed_function_tags_reject_partial_values_strict_and_non_eos() {
        for invalid in [
            "<tool_call><function=lookup>",
            "<tool_call><function=lookup><parameter=city>Paris",
            "<tool_call><function=lookup><parameter=city>Paris</tool_call>",
            "<tool_call><function=lookup><parameter=city>Paris</parameter><parameter=n>3",
            "<tool_call><function=lookup><parameter=city>Paris</parameter></func",
            "<tool_call><function=lookup><parameter=city>Paris</parameter>trailing",
            "<tool_call><function=lookup><parameter=city>Paris</parameter><parameter=n>3</tool_call>",
        ] {
            for split in invalid.char_indices().map(|(at, _)| at) {
                let mut parser = ChatMlOutput::new(OutputConfig {
                    start: crate::output::tagged::OutputStart::Content,
                    ..config()
                });
                let pushed = parser
                    .push(Input::Text(&invalid[..split]))
                    .and_then(|_| parser.push(Input::Text(&invalid[split..])));
                assert!(
                    pushed.is_err() || parser.finish(Termination::Eos).is_err(),
                    "{invalid:?} at split {split}"
                );
            }
        }
        // Strict function tools still require explicit `</function>`.
        let strict_config = OutputConfig {
            structured: false,
            start: crate::output::tagged::OutputStart::Content,
            tools: vec![json!({"type":"function","function":{
                "name":"lookup","strict":true,
                "parameters":{"type":"object","additionalProperties":false,"required":["city"],
                    "properties":{"city":{"type":"string"}}}
            }})],
        };
        for strict_missing in [
            "<tool_call><function=lookup><parameter=city>Paris</parameter>",
            "<tool_call><function=lookup><parameter=city>Paris</parameter></tool_call>",
        ] {
            let mut parser = ChatMlOutput::new(strict_config.clone());
            let pushed = parser.push(Input::Text(strict_missing));
            assert!(
                pushed.is_err() || parser.finish(Termination::Eos).is_err(),
                "{strict_missing:?}"
            );
        }
        // Direct ToolDialect::parse / parse_eos and OutputStart::ToolBody enforce closing rules.
        assert_eq!(
            FunctionTags::<true>::parse(
                "<function=lookup><parameter=city>Paris</parameter></function>",
                &config().tools,
            )
            .unwrap(),
            vec![("lookup".into(), r#"{"city":"Paris"}"#.into())]
        );
        assert!(
            FunctionTags::<true>::parse(
                "<function=lookup><parameter=city>Paris</parameter>",
                &config().tools,
            )
            .is_err()
        );
        assert!(FunctionTags::<true>::parse_eos("<function=lookup>", &config().tools).is_err());
        let mut tool_body = ChatMlOutput::new(OutputConfig {
            start: crate::output::tagged::OutputStart::ToolBody,
            ..config()
        });
        tool_body.push(Input::Text("<function=lookup>")).unwrap();
        assert!(tool_body.finish(Termination::Eos).is_err());

        // Non-EOS termination causes always omit unclosed calls.
        for cause in [
            Termination::OutputLimit,
            Termination::UserStop,
            Termination::Cancelled,
            Termination::ExecutionError,
        ] {
            let mut parser = ChatMlOutput::new(OutputConfig {
                start: crate::output::tagged::OutputStart::Content,
                ..config()
            });
            parser
                .push(Input::Text(
                    "<tool_call><function=lookup><parameter=city>Paris</parameter>",
                ))
                .unwrap();
            assert!(parser.finish(cause).unwrap().is_empty(), "{cause:?}");
        }
    }

    #[test]
    fn starts_call_is_prefix_monotonic_and_possible_parameter_start_covers_all_prefixes() {
        // Every whitespace-padded `< parameter = name >` prefix before `>` must keep
        // `possible_parameter_start` true so streaming never misclassifies it as prose.
        for sp1 in ["", " ", "\n\t"] {
            for sp2 in ["", " ", "\n"] {
                for sp3 in ["", " ", "\t"] {
                    for name in ["k", "city", "α_1"] {
                        let full = format!("<{sp1}parameter{sp2}={sp3}{name}>");
                        assert_eq!(parameter_start(&full), Some((name, "")), "{full:?}");
                        for (at, _) in full.char_indices() {
                            if at == 0 {
                                continue;
                            }
                            let prefix = &full[..at];
                            assert!(parameter_start(prefix).is_none(), "{prefix:?}");
                            assert!(possible_parameter_start(prefix), "{prefix:?}");
                        }
                    }
                }
            }
        }
        // Exhaustively check prefix monotonicity of `FunctionTags::starts_call` across
        // `<tool_call>` and bare `<function=` openers and every UTF-8 prefix boundary.
        const TOKENS: [&str; 10] = [
            "<function=",
            "f",
            ">",
            " ",
            "\n",
            "<parameter=",
            "< param",
            "</function>",
            "ized>",
            "α",
        ];
        let (mut saw_true, mut saw_false, mut saw_none) = (false, false, false);
        for opener in ["<tool_call>", "<function="] {
            for &a in &TOKENS {
                for &b in &TOKENS {
                    for &c in &TOKENS {
                        let full = format!("{opener}{a}{b}{c}");
                        let mut prev: Option<bool> = None;
                        for (at, _) in full.char_indices().chain([(full.len(), '\0')]) {
                            if at < opener.len() {
                                continue;
                            }
                            let prefix = &full[..at];
                            let decision = FunctionTags::<true>::starts_call(prefix);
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
                            prev = prev.or(decision);
                        }
                    }
                }
            }
        }
        assert!(saw_true && saw_false && saw_none);
    }

    #[test]
    fn unconstrained_nested_and_top_level_schemas_preserve_json_types() {
        let apply_filters = json!({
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
                                    "operator": {"type": "string"},
                                    "value": {},
                                    "type": {"type": "string"}
                                },
                                "required": ["column", "operator", "value"],
                                "additionalProperties": false
                            }
                        },
                        "payload": {},
                        "described": {"description": "Any JSON value"},
                        "union_any": {"anyOf": [{"type": "string"}, {}]},
                        "all_string": {"allOf": [{"description": "code"}, {"type": "string"}]},
                        "obj_or_str": {"anyOf": [{"type": "object"}, {"type": "string"}]},
                        "raw_text": {"type": "string"}
                    },
                    "additionalProperties": true
                }
            }
        });
        let call = concat!(
            "<tool_call>\n<function=apply_filters>\n",
            "<parameter=filters>\n",
            r#"[{"column":"name","operator":"any of","value":["user_input"]},{"column":"type","operator":"any of","value":["SPAN"]},{"column":"meta","operator":"eq","value":{"k":1}},{"column":"count","operator":"eq","value":42},{"column":"flag","operator":"eq","value":true},{"column":"empty","operator":"eq","value":null},{"column":"literal","operator":"eq","value":"42"}]"#,
            "\n</parameter>\n",
            "<parameter=payload>\n[\"a\",\"b\"]\n</parameter>\n",
            "<parameter=described>\n{\"x\":true}\n</parameter>\n",
            "<parameter=union_any>\n[1,2]\n</parameter>\n",
            "<parameter=all_string>\n[1,2]\n</parameter>\n",
            "<parameter=obj_or_str>\n3\n</parameter>\n",
            "<parameter=raw_text>\n[\"stay_string\"]\n</parameter>\n",
            "<parameter=extra>\n[\"from_additional\"]\n</parameter>\n",
            "</function>\n</tool_call>"
        );
        let mut parser = Harness::new(
            OutputConfig {
                structured: false,
                start: crate::output::tagged::OutputStart::Content,
                tools: vec![apply_filters],
            },
            "untyped".into(),
        );
        parser.push(call).unwrap();
        parser.finish().unwrap();
        let args: Value = serde_json::from_str(
            parser.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            args,
            json!({
                "filters": [
                    {"column": "name", "operator": "any of", "value": ["user_input"]},
                    {"column": "type", "operator": "any of", "value": ["SPAN"]},
                    {"column": "meta", "operator": "eq", "value": {"k": 1}},
                    {"column": "count", "operator": "eq", "value": 42},
                    {"column": "flag", "operator": "eq", "value": true},
                    {"column": "empty", "operator": "eq", "value": null},
                    {"column": "literal", "operator": "eq", "value": "42"}
                ],
                "payload": ["a", "b"],
                "described": {"x": true},
                "union_any": [1, 2],
                "all_string": "[1,2]",
                "obj_or_str": "3",
                "raw_text": "[\"stay_string\"]",
                "extra": ["from_additional"]
            })
        );

        // Plain non-JSON text remains a string under unconstrained schemas,
        // undeclared parameters remain strings, and typeless container schemas
        // still coerce typed nested leaves.
        assert_eq!(
            parameter_value(
                "plain text",
                Some(&json!({})),
                &mut crate::output::tagged::SchemaWork::new(None)
            )
            .unwrap(),
            json!("plain text")
        );
        assert_eq!(
            parameter_value(
                "42",
                None,
                &mut crate::output::tagged::SchemaWork::new(None)
            )
            .unwrap(),
            json!("42")
        );
        let nested_schema = json!({
            "properties": {
                "items": {"items": {"type": "integer"}},
                "const_num": {"const": 5},
                "nested": {
                    "type": "array",
                    "items": {"properties": {"n": {"type": "integer"}}}
                }
            }
        });
        assert_eq!(
            parameter_value(
                r#"{"items":["3","4"],"const_num":"5","nested":"[{\"n\":\"6\"}]"}"#,
                Some(&nested_schema),
                &mut crate::output::tagged::SchemaWork::new(None),
            )
            .unwrap(),
            json!({"items": [3, 4], "const_num": 5, "nested": [{"n": 6}]})
        );
    }

    #[test]
    fn literal_closing_tool_tag_inside_parameter_value_parses_across_every_split() {
        let cases: &[(&str, &[(&str, Value)])] = &[
            (
                "</think><tool_call><function=lookup><parameter=city>grep </tool_call> pattern</parameter></function></tool_call>",
                &[("lookup", json!({"city": "grep </tool_call> pattern"}))],
            ),
            (
                "</think><tool_call><function=lookup><parameter=city>a</tool_call>b</function></tool_call>",
                &[("lookup", json!({"city": "a</tool_call>b"}))],
            ),
            (
                "</think><tool_call><function=lookup><parameter=city>a</tool_call>b</ parameter ></function></tool_call>",
                &[("lookup", json!({"city": "a</tool_call>b"}))],
            ),
            (
                "</think><tool_call><function=lookup><parameter=city>a</tool_call>b</parameter></function></tool_call><tool_call><function=lookup><parameter=city>c</parameter></function></tool_call>",
                &[
                    ("lookup", json!({"city": "a</tool_call>b"})),
                    ("lookup", json!({"city": "c"})),
                ],
            ),
        ];
        for &(text, expected_calls) in cases {
            for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
                for compact in [false, true] {
                    let mut output = Accumulator::new("chatml-literal-close".into());
                    if compact {
                        let mut parser = CompactChatMlOutput::new(config());
                        for part in [&text[..split], &text[split..]] {
                            output
                                .apply(parser.push(Input::Text(part)).unwrap())
                                .unwrap();
                        }
                        output
                            .apply(parser.finish(Termination::Eos).unwrap())
                            .unwrap();
                    } else {
                        let mut parser = ChatMlOutput::new(config());
                        for part in [&text[..split], &text[split..]] {
                            output
                                .apply(parser.push(Input::Text(part)).unwrap())
                                .unwrap();
                        }
                        output
                            .apply(parser.finish(Termination::Eos).unwrap())
                            .unwrap();
                    }
                    output.finish().unwrap();
                    let message = output.message();
                    let calls = message["tool_calls"].as_array().unwrap();
                    assert_eq!(calls.len(), expected_calls.len(), "split {split} compact {compact}");
                    for ((name, expected_args), call) in expected_calls.iter().zip(calls.iter()) {
                        assert_eq!(call["function"]["name"], *name, "split {split} compact {compact}");
                        let args: Value = serde_json::from_str(
                            call["function"]["arguments"].as_str().unwrap(),
                        )
                        .unwrap();
                        assert_eq!(&args, expected_args, "split {split} compact {compact}");
                    }
                }
            }
        }

        // Single-character streaming handles literal `</tool_call>` inside `<parameter>`.
        let mut parser = ChatMlOutput::new(config());
        let mut output = Accumulator::new("chatml-char-by-char".into());
        let mut char_buf = [0u8; 4];
        for ch in cases[0].0.chars() {
            let s = ch.encode_utf8(&mut char_buf);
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
        assert_eq!(args, json!({"city": "grep </tool_call> pattern"}));

        // Unterminated `<parameter>` followed by `</tool_call>` and EOS still fails.
        let mut parser = ChatMlOutput::new(config());
        let pushed = parser.push(Input::Text(
            "</think><tool_call><function=lookup><parameter=city>unfinished</tool_call>",
        ));
        assert!(pushed.is_err() || parser.finish(Termination::Eos).is_err());

        // Strict tool with literal `</tool_call>` succeeds when closed and fails when unclosed at EOS.
        let strict_tools = vec![json!({"type":"function", "function": {
            "name":"strict_lookup", "strict":true,
            "parameters":{"type":"object", "additionalProperties":false, "required":["city"],
                "properties":{"city":{"type":"string"}}}
        }})];
        let mut parser = ChatMlOutput::new(OutputConfig {
            tools: strict_tools.clone(),
            ..config()
        });
        let mut output = Accumulator::new("chatml-strict-closed".into());
        output
            .apply(
                parser
                    .push(Input::Text(
                        "</think><tool_call><function=strict_lookup><parameter=city>a</tool_call>b</parameter></function></tool_call>",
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
            r#"{"city":"a</tool_call>b"}"#
        );

        let mut parser = ChatMlOutput::new(OutputConfig {
            tools: strict_tools,
            ..config()
        });
        parser
            .push(Input::Text(
                "</think><tool_call><function=strict_lookup><parameter=city>a</tool_call>b</parameter>",
            ))
            .unwrap();
        assert!(parser.finish(Termination::Eos).is_err());

        // Many literal `</tool_call>` markers inside one `<parameter>` scan linearly.
        let repeated = "</tool_call>".repeat(40_000);
        let large = format!(
            "</think><tool_call><function=lookup><parameter=city>{repeated}</parameter></function></tool_call>"
        );
        let mut parser = ChatMlOutput::new(config());
        let mut output = Accumulator::new("chatml-linear".into());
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
        assert_eq!(args["city"].as_str().unwrap(), repeated);
    }

    #[test]
    fn local_schema_refs_guide_scalar_nested_and_strict_parameters() {
        // Non-strict: $defs, definitions, RFC 6901 ~1/~0 escapes, chained $ref,
        // nested $ref objects/arrays, Pydantic Optional[$ref] (anyOf + null),
        // top-level $ref parameters, cyclic/dangling/external $ref fallbacks.
        let tools = vec![
            json!({
                "type": "function",
                "function": {
                    "name": "lookup",
                    "parameters": {
                        "$defs": {
                            "Zip": {"type": "string"},
                            "Flag": {"type": "boolean"},
                            "AliasZip": {"$ref": "#/$defs/Zip"},
                            "a/b~c": {"type": "string"},
                            "Item": {
                                "type": "object",
                                "properties": {
                                    "count": {"type": "integer"},
                                    "code": {"$ref": "#/$defs/Zip"}
                                }
                            },
                            "Ids": {"type": "array", "items": {"type": "integer"}},
                            "Loop": {"$ref": "#/$defs/Loop"}
                        },
                        "definitions": {
                            "LegacyStr": {"type": "string"}
                        },
                        "type": "object",
                        "properties": {
                            "zip": {"$ref": "#/$defs/Zip"},
                            "alias_zip": {"$ref": "#/$defs/AliasZip"},
                            "escaped": {"$ref": "#/$defs/a~1b~0c"},
                            "legacy": {"$ref": "#/definitions/LegacyStr"},
                            "flag": {"$ref": "#/$defs/Flag"},
                            "item": {"anyOf": [{"$ref": "#/$defs/Item"}, {"type": "null"}]},
                            "ids": {"anyOf": [{"$ref": "#/$defs/Ids"}, {"type": "null"}]},
                            "loop": {"$ref": "#/$defs/Loop"},
                            "missing": {"$ref": "#/$defs/DoesNotExist"},
                            "external": {"$ref": "https://example.invalid/schema.json"}
                        }
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "top_ref",
                    "parameters": {
                        "$defs": {
                            "Args": {
                                "type": "object",
                                "properties": {
                                    "zip": {"type": "string"},
                                    "count": {"type": "integer"}
                                }
                            }
                        },
                        "$ref": "#/$defs/Args"
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "strict_ref",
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

        let mut parser = Harness::new(
            OutputConfig {
                tools: tools.clone(),
                ..config()
            },
            "chatml-refs".into(),
        );
        parser
            .push(
                "</think><tool_call><function=lookup>\
<parameter=zip>12345</parameter>\
<parameter=alias_zip>true</parameter>\
<parameter=escaped>42</parameter>\
<parameter=legacy>null</parameter>\
<parameter=flag>True</parameter>\
<parameter=item>{\"count\":\"7\",\"code\":\"009\"}</parameter>\
<parameter=ids>[\"1\",\"2\"]</parameter>\
<parameter=loop>99</parameter>\
<parameter=missing>88</parameter>\
<parameter=external>77</parameter>\
</function></tool_call>",
            )
            .unwrap();
        parser.finish().unwrap();
        let args: Value = serde_json::from_str(
            parser.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            args,
            json!({
                "zip": "12345",
                "alias_zip": "true",
                "escaped": "42",
                "legacy": "null",
                "flag": true,
                "item": {"count": 7, "code": "009"},
                "ids": [1, 2],
                "loop": 99,
                "missing": 88,
                "external": 77
            })
        );

        let mut top = Harness::new(
            OutputConfig {
                tools: tools.clone(),
                ..config()
            },
            "chatml-top-ref".into(),
        );
        top.push("</think><tool_call><function=top_ref><parameter=zip>00123</parameter><parameter=count>007</parameter></function></tool_call>")
            .unwrap();
        top.finish().unwrap();
        let top_args: Value = serde_json::from_str(
            top.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(top_args, json!({"zip": "00123", "count": 7}));

        let mut strict = Harness::new(
            OutputConfig { tools, ..config() },
            "chatml-strict-ref".into(),
        );
        strict
            .push(
                "</think><tool_call><function=strict_ref>\
<parameter=big>123456789012345678901234567890</parameter>\
<parameter=payload>{\"text\":\"a</parameter>b</tool_call>c\"}</parameter>\
</function></tool_call>",
            )
            .unwrap();
        strict.finish().unwrap();
        assert_eq!(
            strict.message()["tool_calls"][0]["function"]["arguments"],
            r#"{"big":123456789012345678901234567890,"payload":{"text":"a</parameter>b</tool_call>c"}}"#
        );

        // Edge cases: boolean `false` behind `$ref`, sibling `type` narrowing, recursive `"#"`
        // self-reference, ambiguous object union (must not coerce), and exponential `$ref` DAG.
        let mut defs = serde_json::Map::new();
        defs.insert("Zip".into(), json!({"type": "string"}));
        defs.insert("Never".into(), json!(false));
        defs.insert("IntOrStr".into(), json!({"type": ["integer", "string"]}));
        for i in 0..32 {
            let next = format!("#/$defs/d{}", i + 1);
            defs.insert(
                format!("d{i}"),
                json!({"anyOf": [{"$ref": next}, {"$ref": next}]}),
            );
        }
        defs.insert("d32".into(), json!({"type": "string"}));
        let edge_tools = vec![json!({
            "type": "function",
            "function": {
                "name": "edge",
                "parameters": {
                    "$defs": defs,
                    "type": "object",
                    "properties": {
                        "with_never": {"anyOf": [{"$ref": "#/$defs/Zip"}, {"$ref": "#/$defs/Never"}]},
                        "narrowed": {"$ref": "#/$defs/IntOrStr", "type": "string"},
                        "ambiguous": {
                            "anyOf": [
                                {"type": "object", "properties": {"x": {"type": "integer"}}},
                                {"type": "object", "properties": {"x": {"type": "string"}}}
                            ]
                        },
                        "node": {"$ref": "#"},
                        "val": {"type": "integer"},
                        "dag": {"$ref": "#/$defs/d0"}
                    }
                }
            }
        })];
        let mut edge = Harness::new(
            OutputConfig {
                tools: edge_tools,
                ..config()
            },
            "chatml-ref-edges".into(),
        );
        // Place `<parameter=dag>` first to verify order independence and memoized DAG resolution.
        edge.push(
            "</think><tool_call><function=edge>\
<parameter=dag>999</parameter>\
<parameter=with_never>12345</parameter>\
<parameter=narrowed>42</parameter>\
<parameter=ambiguous>{\"x\":\"123\"}</parameter>\
<parameter=node>{\"val\":\"7\",\"node\":{\"val\":\"8\"}}</parameter>\
</function></tool_call>",
        )
        .unwrap();
        edge.finish().unwrap();
        let edge_args: Value = serde_json::from_str(
            edge.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            edge_args,
            json!({
                "dag": "999",
                "with_never": "12345",
                "narrowed": "42",
                "ambiguous": {"x": "123"},
                "node": {"val": 7, "node": {"val": 8}}
            })
        );
    }

    #[test]
    fn integral_float_literals_and_composite_unions_follow_schema_and_budget() {
        // Integral float literals match integer schemas in enum/const and multi-type declarations.
        assert_eq!(
            parameter_value(
                "1.0",
                Some(&json!({"enum": [1.0, "a"]})),
                &mut crate::output::tagged::SchemaWork::new(None)
            )
            .unwrap(),
            json!(1.0)
        );
        assert_eq!(
            parameter_value(
                "1.0",
                Some(&json!({"type": ["integer", "string"]})),
                &mut crate::output::tagged::SchemaWork::new(None)
            )
            .unwrap(),
            json!(1.0)
        );
        assert_eq!(
            parameter_value(
                "1e3",
                Some(&json!({"type": ["integer", "string"]})),
                &mut crate::output::tagged::SchemaWork::new(None)
            )
            .unwrap(),
            json!(1e3)
        );
        assert_eq!(
            parameter_value(
                "1.5",
                Some(&json!({"type": ["integer", "string"]})),
                &mut crate::output::tagged::SchemaWork::new(None)
            )
            .unwrap(),
            json!("1.5")
        );

        // Composite `$ref` + `allOf`, `$ref` + `anyOf`, `allOf`-wrapped `Optional[$ref]`, and
        // empty `anyOf` alongside `oneOf` preserve sibling schemas without dropping branches.
        let composite_tools = vec![json!({
            "type": "function",
            "function": {
                "name": "comp",
                "parameters": {
                    "$defs": {
                        "Base": {
                            "type": "object",
                            "properties": {"base_n": {"type": "integer"}}
                        },
                        "Item": {
                            "type": "object",
                            "properties": {
                                "count": {"type": "integer"},
                                "code": {"type": "string"}
                            }
                        },
                        "Ids": {
                            "type": "array",
                            "items": {"type": "integer"}
                        }
                    },
                    "type": "object",
                    "properties": {
                        "ref_allof": {
                            "$ref": "#/$defs/Base",
                            "allOf": [{"properties": {"extra_n": {"type": "integer"}}}]
                        },
                        "ref_anyof": {
                            "$ref": "#/$defs/Base",
                            "anyOf": [
                                {"type": "object", "properties": {"opt_n": {"type": "integer"}}},
                                {"type": "null"}
                            ]
                        },
                        "allof_opt": {
                            "allOf": [{"anyOf": [{"$ref": "#/$defs/Item"}, {"type": "null"}]}]
                        },
                        "empty_anyof": {
                            "anyOf": [],
                            "oneOf": [{"$ref": "#/$defs/Item"}, {"type": "null"}]
                        },
                        "empty_props_anyof": {
                            "type": "object",
                            "properties": {},
                            "anyOf": [{"$ref": "#/$defs/Item"}, {"type": "null"}]
                        },
                        "false_items_anyof": {
                            "items": false,
                            "anyOf": [{"$ref": "#/$defs/Ids"}, {"type": "null"}]
                        }
                    }
                }
            }
        })];
        let mut comp = Harness::new(
            OutputConfig {
                tools: composite_tools,
                ..config()
            },
            "chatml-composite-unions".into(),
        );
        comp.push(
            "</think><tool_call><function=comp>\
<parameter=ref_allof>{\"base_n\":\"1\",\"extra_n\":\"2\"}</parameter>\
<parameter=ref_anyof>{\"base_n\":\"3\"}</parameter>\
<parameter=allof_opt>{\"count\":\"4\",\"code\":\"005\"}</parameter>\
<parameter=empty_anyof>{\"count\":\"6\",\"code\":\"007\"}</parameter>\
<parameter=empty_props_anyof>{\"count\":\"8\",\"code\":\"009\"}</parameter>\
<parameter=false_items_anyof>[\"10\",\"11\"]</parameter>\
</function></tool_call>",
        )
        .unwrap();
        comp.finish().unwrap();
        let comp_args: Value = serde_json::from_str(
            comp.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            comp_args,
            json!({
                "ref_allof": {"base_n": 1, "extra_n": 2},
                "ref_anyof": {"base_n": 3},
                "allof_opt": {"count": 4, "code": "005"},
                "empty_anyof": {"count": 6, "code": "007"},
                "empty_props_anyof": {"count": 8, "code": "009"},
                "false_items_anyof": [10, 11]
            })
        );

        // Memoized diamond `$ref` DAGs resolve cleanly in O(nodes) work, and a genuinely
        // budget-exhausting >32k-branch union stays bounded without poisoning later parameters.
        let mut defs = serde_json::Map::new();
        for i in 0..13 {
            let next = format!("#/$defs/w{}", i + 1);
            defs.insert(
                format!("w{i}"),
                json!({"anyOf": [{"$ref": next}, {"$ref": next}]}),
            );
        }
        defs.insert("w13".into(), json!({"type": "string"}));
        for i in 0..32 {
            let next = format!("#/$defs/d{}", i + 1);
            defs.insert(
                format!("d{i}"),
                json!({"anyOf": [{"$ref": next}, {"$ref": next}]}),
            );
        }
        defs.insert("d32".into(), json!({"type": "integer"}));
        let wide_branches: Vec<Value> = (0..128).map(|_| json!({"$ref": "#/$defs/w0"})).collect();
        let wide_schema = json!({"anyOf": wide_branches});
        let wide_root = json!({"$defs": defs.clone(), "type": "object", "properties": {"wide": wide_schema.clone()}});
        let mut union_work = crate::output::tagged::SchemaWork::new(Some(&wide_root));
        assert_eq!(
            crate::output::tagged::unwrap_unique_union(
                &wide_root["properties"]["wide"],
                crate::output::tagged::TypeMask::OBJ,
                &mut union_work
            ),
            &wide_root["properties"]["wide"]
        );
        assert!(!union_work.is_exhausted());

        let exhaust_branches: Vec<Value> = (0..(crate::output::tagged::MAX_SCHEMA_WORK + 64))
            .map(|_| json!({"type": "string"}))
            .collect();
        let exhaust_schema = json!({"anyOf": exhaust_branches});
        let mut exhaust_work = crate::output::tagged::SchemaWork::new(Some(&exhaust_schema));
        assert_eq!(
            crate::output::tagged::unwrap_unique_union(
                &exhaust_schema,
                crate::output::tagged::TypeMask::OBJ,
                &mut exhaust_work
            ),
            &exhaust_schema
        );
        assert!(exhaust_work.is_exhausted());

        let dos_tools = vec![json!({
            "type": "function",
            "function": {
                "name": "dos",
                "parameters": {
                    "$defs": defs,
                    "type": "object",
                    "properties": {
                        "wide": wide_schema,
                        "arr": {"type": "array", "items": {"$ref": "#/$defs/d0"}},
                        "exhaust": exhaust_schema,
                        "zip": {"type": "string"},
                        "node": {"type": "object", "properties": {"val": {"type": "integer"}}}
                    }
                }
            }
        })];
        let mut dos_wide = Harness::new(
            OutputConfig {
                tools: dos_tools.clone(),
                ..config()
            },
            "chatml-shared-budget-wide".into(),
        );
        dos_wide
            .push(
                "</think><tool_call><function=dos>\
<parameter=exhaust>999</parameter>\
<parameter=wide>{\"a\":\"1\"}</parameter>\
<parameter=zip>12345</parameter>\
<parameter=node>{\"val\":\"7\"}</parameter>\
<parameter=undeclared>88</parameter>\
</function></tool_call>",
            )
            .unwrap();
        dos_wide.finish().unwrap();
        let wide_args: Value = serde_json::from_str(
            dos_wide.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            wide_args,
            json!({
                "exhaust": 999,
                "wide": "{\"a\":\"1\"}",
                "zip": "12345",
                "node": {"val": 7},
                "undeclared": "88"
            })
        );

        let mut dos_arr = Harness::new(
            OutputConfig {
                tools: dos_tools,
                ..config()
            },
            "chatml-shared-budget-arr".into(),
        );
        let many_items = format!("[{}]", vec!["\"1\""; 64].join(","));
        dos_arr
            .push(&format!(
                "</think><tool_call><function=dos><parameter=arr>{many_items}</parameter></function></tool_call>"
            ))
            .unwrap();
        dos_arr.finish().unwrap();
        let arr_args: Value = serde_json::from_str(
            dos_arr.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        let arr = arr_args["arr"].as_array().unwrap();
        assert_eq!(arr.len(), 64);
        assert_eq!(arr[0], json!(1));
        assert_eq!(arr[63], json!(1));
    }

    #[test]
    fn large_arrays_and_budget_exhausting_parameters_do_not_poison_siblings() {
        // Large $ref-free array (>12,000 elements) followed by string and undeclared parameters.
        let n = 15_000;
        let ids_payload = format!("[{}]", vec!["\"1\""; n].join(","));
        let large_tools = vec![json!({
            "type": "function",
            "function": {
                "name": "batch",
                "parameters": {
                    "$defs": {
                        "Row": {
                            "type": "object",
                            "properties": {
                                "a": {"type": "integer"},
                                "b": {"type": "string"},
                                "c": {"type": "boolean"},
                                "d": {"type": "number"}
                            }
                        }
                    },
                    "type": "object",
                    "properties": {
                        "ids": {"type": "array", "items": {"type": "integer"}},
                        "rows": {"type": "array", "items": {"$ref": "#/$defs/Row"}},
                        "zip": {"type": "string"}
                    }
                }
            }
        })];
        let mut large = Harness::new(
            OutputConfig {
                tools: large_tools.clone(),
                ..config()
            },
            "chatml-large-array".into(),
        );
        large
            .push(&format!(
                "</think><tool_call><function=batch>\
<parameter=ids>{ids_payload}</parameter>\
<parameter=zip>12345</parameter>\
<parameter=extra>99</parameter>\
</function></tool_call>"
            ))
            .unwrap();
        large.finish().unwrap();
        let args: Value = serde_json::from_str(
            large.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        let ids = args["ids"].as_array().unwrap();
        assert_eq!(ids.len(), n);
        assert_eq!(ids[0], json!(1));
        assert_eq!(ids[n - 1], json!(1));
        assert_eq!(args["zip"], json!("12345"));
        assert_eq!(args["extra"], json!("99"));

        // Large array of 4-field $ref objects followed by a string parameter.
        let m = 4_000;
        let rows_payload = format!(
            "[{}]",
            vec![r#"{"a":"1","b":"002","c":"true","d":"1.5"}"#; m].join(",")
        );
        let mut obj_arr = Harness::new(
            OutputConfig {
                tools: large_tools,
                ..config()
            },
            "chatml-large-obj-array".into(),
        );
        obj_arr
            .push(&format!(
                "</think><tool_call><function=batch>\
<parameter=rows>{rows_payload}</parameter>\
<parameter=zip>00123</parameter>\
</function></tool_call>"
            ))
            .unwrap();
        obj_arr.finish().unwrap();
        let obj_args: Value = serde_json::from_str(
            obj_arr.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        let rows = obj_args["rows"].as_array().unwrap();
        assert_eq!(rows.len(), m);
        assert_eq!(rows[0], json!({"a": 1, "b": "002", "c": true, "d": 1.5}));
        assert_eq!(
            rows[m - 1],
            json!({"a": 1, "b": "002", "c": true, "d": 1.5})
        );
        assert_eq!(obj_args["zip"], json!("00123"));

        // Array of stringified objects and ambiguous object unions hoists container unwrapping
        // once per array rather than re-running unwrap_unique_union per element.
        let ambig_branches: Vec<Value> = (0..24)
            .map(|_| json!({"type": "object", "properties": {"a": {"type": "integer"}}}))
            .collect();
        let ambig_schema = json!({
            "type": "array",
            "items": {"anyOf": ambig_branches}
        });
        let mut ambig_work = crate::output::tagged::SchemaWork::new(Some(&ambig_schema));
        let ambig_payload = format!("[{}]", vec![r#"{"a":"1"}"#; 2_000].join(","));
        let ambig_val =
            parameter_value(&ambig_payload, Some(&ambig_schema), &mut ambig_work).unwrap();
        assert!(!ambig_work.is_exhausted());
        assert_eq!(ambig_val.as_array().unwrap().len(), 2_000);
        assert_eq!(ambig_val[0], json!({"a": "1"}));

        let stringified_schema = json!({
            "$defs": {
                "Row": {"type": "object", "properties": {"a": {"type": "integer"}}}
            },
            "type": "array",
            "items": {"anyOf": [{"$ref": "#/$defs/Row"}, {"type": "null"}]}
        });
        let mut str_work = crate::output::tagged::SchemaWork::new(Some(&stringified_schema));
        let str_val = parameter_value(
            r#"["{\"a\":\"7\"}", "{\"a\":\"8\"}"]"#,
            Some(&stringified_schema),
            &mut str_work,
        )
        .unwrap();
        assert_eq!(str_val, json!([{"a": 7}, {"a": 8}]));

        // Strict-mode raw integer and container parameters remain isolated after an exhausting param.
        let exhaust_branches: Vec<Value> = (0..(crate::output::tagged::MAX_SCHEMA_WORK + 64))
            .map(|_| json!({"type": "string"}))
            .collect();
        let strict_tools = vec![json!({
            "type": "function",
            "function": {
                "name": "strict_order",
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
        })];
        let mut strict = Harness::new(
            OutputConfig {
                tools: strict_tools,
                ..config()
            },
            "chatml-strict-isolated-budget".into(),
        );
        strict
            .push(
                "</think><tool_call><function=strict_order>\
<parameter=exhaust>42</parameter>\
<parameter=big>123456789012345678901234567890</parameter>\
<parameter=payload>{\"text\":\"a</parameter>b</tool_call>c\"}</parameter>\
</function></tool_call>",
            )
            .unwrap();
        strict.finish().unwrap();
        assert_eq!(
            strict.message()["tool_calls"][0]["function"]["arguments"],
            r#"{"exhaust":42,"big":123456789012345678901234567890,"payload":{"text":"a</parameter>b</tool_call>c"}}"#
        );
    }
}
