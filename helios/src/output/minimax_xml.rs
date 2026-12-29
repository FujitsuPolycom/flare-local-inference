/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Namespace-delimited invocations with recursively typed XML arguments.

use crate::Result;
use serde_json::{Map, Value};
use std::collections::HashSet;

const NAMESPACE: &str = "]<]minimax[>[";
const ELEMENT: &str = "]<]minimax[>[<";
const INVOKE: &str = "]<]minimax[>[<invoke name=";
const INVOKE_END: &str = "]<]minimax[>[</invoke>";

enum Element {
    Text(String),
    Children(Vec<(String, Element)>),
}

fn element(text: &str, depth: usize) -> Option<(String, Element, &str)> {
    if depth > 128 {
        return None;
    }
    let (name, mut rest) = text.strip_prefix(ELEMENT)?.split_once('>')?;
    if name.trim().is_empty() || name.starts_with('/') {
        return None;
    }
    let close = format!("{NAMESPACE}</{name}>");
    let mut children = Vec::new();
    let mut body = String::new();
    loop {
        let at = rest.find(NAMESPACE)?;
        body.push_str(&rest[..at]);
        rest = &rest[at..];
        if let Some(tail) = rest.strip_prefix(&close) {
            rest = tail;
            break;
        }
        let (child_name, child, tail) = element(rest, depth + 1)?;
        children.push((child_name, child));
        rest = tail;
    }
    let value = if children.is_empty() {
        Element::Text(body)
    } else {
        if !body.trim().is_empty() {
            let mut key = "$text".to_owned();
            while children.iter().any(|(name, _)| name == &key) {
                key.insert(0, '$');
            }
            children.push((key, Element::Text(body)));
        }
        Element::Children(children)
    };
    Some((name.to_owned(), value, rest))
}

#[derive(Clone, Copy)]
struct ContainerMatch<'a> {
    kind: &'static str,
    schema: &'a Value,
    has_fields: bool,
    via_union: bool,
}

fn container<'a>(
    schema: &'a Value,
    work: &mut super::tagged::SchemaWork<'a>,
) -> Option<(&'static str, &'a Value)> {
    let allowed = work.schema_type_mask(schema)
        & (super::tagged::TypeMask::ARR | super::tagged::TypeMask::OBJ);
    if work.is_exhausted() || allowed == 0 {
        return None;
    }
    let found = container_inner(schema, allowed, 0, work)?;
    (!work.is_exhausted()).then_some((found.kind, found.schema))
}

fn container_inner<'a>(
    schema: &'a Value,
    allowed: u8,
    depth: usize,
    work: &mut super::tagged::SchemaWork<'a>,
) -> Option<ContainerMatch<'a>> {
    if depth >= super::tagged::MAX_SCHEMA_DEPTH {
        return None;
    }
    if depth > 0 && !work.consume() {
        return None;
    }
    let mut best = None;
    for (kind, bit) in [
        ("array", super::tagged::TypeMask::ARR),
        ("object", super::tagged::TypeMask::OBJ),
    ] {
        if allowed & bit != 0
            && (schema["type"].as_str() == Some(kind)
                || schema["type"]
                    .as_array()
                    .is_some_and(|types| types.iter().any(|v| v == kind)))
        {
            if super::tagged::has_direct_fields(schema, bit) {
                return Some(ContainerMatch {
                    kind,
                    schema,
                    has_fields: true,
                    via_union: false,
                });
            }
            if best.is_none() {
                best = Some(ContainerMatch {
                    kind,
                    schema,
                    has_fields: false,
                    via_union: false,
                });
            }
        }
    }
    if best.is_none() {
        if schema.get("type").is_some() {
            return None;
        }
        for (kind, bit, has_keyword) in [
            (
                "array",
                super::tagged::TypeMask::ARR,
                schema.get("items").is_some() || schema.get("prefixItems").is_some(),
            ),
            (
                "object",
                super::tagged::TypeMask::OBJ,
                schema.get("properties").is_some() || schema.get("additionalProperties").is_some(),
            ),
        ] {
            if allowed & bit == 0 || !has_keyword {
                continue;
            }
            if super::tagged::has_direct_fields(schema, bit) {
                return Some(ContainerMatch {
                    kind,
                    schema,
                    has_fields: true,
                    via_union: false,
                });
            }
            if best.is_none() {
                best = Some(ContainerMatch {
                    kind,
                    schema,
                    has_fields: false,
                    via_union: false,
                });
            }
        }
    }
    let target = work.ref_target(schema);
    let any_of = schema
        .get("anyOf")
        .and_then(Value::as_array)
        .filter(|choices| !choices.is_empty());
    let one_of = schema
        .get("oneOf")
        .and_then(Value::as_array)
        .filter(|choices| !choices.is_empty());
    let all_of = schema
        .get("allOf")
        .and_then(Value::as_array)
        .filter(|choices| !choices.is_empty());
    if target.is_none() && any_of.is_none() && one_of.is_none() && all_of.is_none() {
        return best;
    }
    if depth == 0 && !work.consume() {
        return None;
    }
    if let Some(target) = target
        && let Some(found) = container_inner(target, allowed, depth + 1, work)
    {
        if found.has_fields && !found.via_union {
            let resolved = if all_of.is_none() {
                found.schema
            } else {
                schema
            };
            return Some(ContainerMatch {
                kind: found.kind,
                schema: resolved,
                has_fields: true,
                via_union: false,
            });
        }
        if found.has_fields || best.is_none() {
            best = Some(if all_of.is_none() || found.via_union {
                found
            } else {
                ContainerMatch {
                    kind: found.kind,
                    schema,
                    has_fields: false,
                    via_union: false,
                }
            });
        }
    }
    if work.is_exhausted() {
        return None;
    }
    if let Some(choices) = all_of {
        for choice in choices {
            if work.is_exhausted() {
                return None;
            }
            if let Some(found) = container_inner(choice, allowed, depth + 1, work) {
                if found.has_fields && !found.via_union {
                    let resolved = if choices.len() == 1 && !best.is_some_and(|b| b.has_fields) {
                        found.schema
                    } else {
                        schema
                    };
                    return Some(ContainerMatch {
                        kind: found.kind,
                        schema: resolved,
                        has_fields: true,
                        via_union: false,
                    });
                }
                if found.has_fields && !best.is_some_and(|b| b.has_fields) {
                    best = Some(found);
                } else if best.is_none() {
                    best = Some(if choices.len() == 1 || found.via_union {
                        found
                    } else {
                        ContainerMatch {
                            kind: found.kind,
                            schema,
                            has_fields: false,
                            via_union: false,
                        }
                    });
                }
            }
        }
    }
    if work.is_exhausted() {
        return None;
    }
    if best.is_some_and(|b| b.has_fields) {
        return best;
    }
    for choices in [any_of, one_of].into_iter().flatten() {
        for choice in choices {
            if !work.consume() {
                return None;
            }
            let branch_allowed = allowed & work.schema_type_mask(choice);
            if work.is_exhausted() {
                return None;
            }
            if branch_allowed == 0 {
                continue;
            }
            if let Some(mut found) = container_inner(choice, branch_allowed, depth + 1, work) {
                found.via_union = true;
                if found.has_fields {
                    return Some(found);
                }
                if best.is_none() {
                    best = Some(found);
                }
            }
        }
    }
    if work.is_exhausted() { None } else { best }
}

fn convert<'a>(
    value: Element,
    schema: Option<&'a Value>,
    work: &mut super::tagged::SchemaWork<'a>,
) -> Value {
    let schema = schema.filter(|s| s.is_object() || s.as_bool() == Some(true));
    match value {
        Element::Text(text) => {
            let mask = work.optional_type_mask(schema);
            convert_text(&text, mask, |w| schema.and_then(|s| container(s, w)), work)
        }
        Element::Children(children) => {
            let shape = schema.and_then(|s| container(s, work));
            convert_children(children, shape, work)
        }
    }
}

fn convert_text<'a>(
    text: &str,
    mask: u8,
    shape: impl FnOnce(&mut super::tagged::SchemaWork<'a>) -> Option<(&'static str, &'a Value)>,
    work: &mut super::tagged::SchemaWork<'a>,
) -> Value {
    if text.trim().is_empty() && mask & super::tagged::TypeMask::STR == 0 {
        match shape(work) {
            Some(("array", _)) => return Value::Array(Vec::new()),
            Some(("object", _)) => return Value::Object(Map::new()),
            _ => {}
        }
    }
    super::chatml::scalar_parameter_value_with_mask(text, mask)
}

fn convert_children<'a>(
    children: Vec<(String, Element)>,
    shape: Option<(&'static str, &'a Value)>,
    work: &mut super::tagged::SchemaWork<'a>,
) -> Value {
    match shape {
        Some(("array", array_schema)) => {
            let layout = super::tagged::array_item_layout(array_schema, work);
            let mut fallback_mask = None;
            let mut fallback_shape = None;
            Value::Array(
                children
                    .into_iter()
                    .enumerate()
                    .map(|(index, (_, child))| {
                        if index < layout.tuple_len {
                            let child_schema =
                                super::tagged::lookup_array_item(array_schema, index, work);
                            convert(child, child_schema, work)
                        } else {
                            match child {
                                Element::Text(text) => {
                                    let mask = *fallback_mask.get_or_insert_with(|| {
                                        work.optional_type_mask(layout.fallback)
                                    });
                                    convert_text(
                                        &text,
                                        mask,
                                        |w| {
                                            *fallback_shape.get_or_insert_with(|| {
                                                layout.fallback.and_then(|s| container(s, w))
                                            })
                                        },
                                        work,
                                    )
                                }
                                Element::Children(grand_children) => {
                                    let child_shape = *fallback_shape.get_or_insert_with(|| {
                                        layout.fallback.and_then(|s| container(s, work))
                                    });
                                    convert_children(grand_children, child_shape, work)
                                }
                            }
                        }
                    })
                    .collect(),
            )
        }
        _ => object(children, shape.map(|(_, schema)| schema), false, work),
    }
}

fn object<'a>(
    elements: Vec<(String, Element)>,
    schema: Option<&'a Value>,
    top_level: bool,
    work: &mut super::tagged::SchemaWork<'a>,
) -> Value {
    let mut fields = Map::new();
    let mut repeated = HashSet::new();
    for (name, element) in elements {
        if top_level {
            work.reset_budget();
        }
        let property = schema.and_then(|s| super::tagged::lookup_property(s, &name, work));
        let value = convert(element, property, work);
        if let Some(previous) = fields.get_mut(&name) {
            if repeated.insert(name.clone()) {
                *previous = Value::Array(vec![std::mem::take(previous), value]);
            } else {
                previous.as_array_mut().unwrap().push(value);
            }
        } else {
            fields.insert(name, value);
        }
    }
    Value::Object(fields)
}

pub struct MiniMaxXml;
impl MiniMaxXml {
    fn parse_body(
        body: &str,
        tools: &[Value],
        allow_unclosed_invoke: bool,
    ) -> Result<Vec<(String, String)>> {
        let mut rest = body.trim();
        let mut calls = Vec::new();
        while !rest.is_empty() {
            let invoke = rest
                .strip_prefix(INVOKE)
                .ok_or("XML tool call requires an invoke tag")?;
            let (name, tail) = invoke
                .split_once('>')
                .ok_or("unterminated XML function name")?;
            let name = name.trim().trim_matches(['\'', '"']);
            if name.is_empty() {
                return Err("tool function name is empty".into());
            }
            let (name, function) = crate::output::resolve_tool(tools, name);
            let strict = function.is_some_and(|f| f["strict"].as_bool() == Some(true));
            let schema = function.and_then(|tool| tool.get("parameters"));
            let (mut parameters, next, closed) = match tail.split_once(INVOKE_END) {
                Some((parameters, next)) => (parameters, next, true),
                None if allow_unclosed_invoke && !strict => (tail, "", false),
                None => return Err("unterminated XML invocation".into()),
            };
            let mut values = Vec::new();
            while let Some((name, value, tail)) = element(parameters.trim_start(), 1) {
                values.push((name, value));
                parameters = tail;
            }
            if !closed && (values.is_empty() || !parameters.trim().is_empty()) {
                return Err("unterminated XML invocation".into());
            }
            let mut work = super::tagged::SchemaWork::new(schema);
            calls.push((
                name.to_owned(),
                object(values, schema, true, &mut work).to_string(),
            ));
            rest = next.trim_start();
        }
        if allow_unclosed_invoke && calls.is_empty() {
            return Err("XML tool call requires an invoke tag".into());
        }
        Ok(calls)
    }
}
impl super::tagged::ToolDialect for MiniMaxXml {
    const NAME: &'static str = "namespace XML";
    const TRIM_NEWLINES: bool = false;
    const OPEN: &'static str = "]<]minimax[>[<tool_call>";
    const CLOSE: &'static str = "]<]minimax[>[</tool_call>";
    const FUNCTION: Option<(&'static str, &'static str)> = Some((INVOKE, INVOKE_END));

    fn parse(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        Self::parse_body(body, tools, false)
    }
    fn parse_candidate(body: &str, tools: &[Value]) -> Result<super::tagged::Candidate> {
        Self::parse_body(body, tools, true).map(super::tagged::Candidate::Complete)
    }
    fn parse_eos(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        Self::parse_body(body, tools, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::tagged::ToolDialect;
    use serde_json::json;

    fn parse(parameters: &str, schema: Value) -> Value {
        let body = format!("{INVOKE}'lookup'>{parameters}{INVOKE_END}");
        let tools = [json!({"function":{"name":"lookup","parameters":schema}})];
        serde_json::from_str(&MiniMaxXml::parse(&body, &tools).unwrap()[0].1).unwrap()
    }

    #[test]
    fn nested_arrays_objects_empty_containers_and_repeated_fields() {
        let args = parse(
            &format!(
                "{ELEMENT}items>{ELEMENT}item>{ELEMENT}n>007{NAMESPACE}</n>{NAMESPACE}</item>{NAMESPACE}</items>\
             {ELEMENT}empty>{NAMESPACE}</empty>{ELEMENT}tag>one{NAMESPACE}</tag>\
             {ELEMENT}tag>two{NAMESPACE}</tag>{ELEMENT}tag>three{NAMESPACE}</tag>"
            ),
            json!({"properties":{
                "items":{"type":"array","items":{"type":"object","properties":{"n":{"type":"integer"}}}},
                "empty":{"anyOf":[{"type":"array"},{"type":"null"}]}
            }}),
        );
        assert_eq!(
            args,
            json!({"items":[{"n":7}],"empty":[],"tag":["one","two","three"]})
        );
    }

    #[test]
    fn mixed_text_keeps_literal_markup_and_does_not_overwrite_children() {
        let args = parse(
            &format!(
                "{ELEMENT}data>before<b>literal</b>{ELEMENT}$text>child{NAMESPACE}</$text>after{NAMESPACE}</data>"
            ),
            json!({}),
        );
        assert_eq!(
            args,
            json!({"data":{"$text":"child","$$text":"before<b>literal</b>after"}})
        );
    }

    #[test]
    fn incomplete_parameter_retains_completed_arguments_without_partial_emission() {
        let args = parse(
            &format!("{ELEMENT}a>1{NAMESPACE}</a>{ELEMENT}b>broken"),
            json!({}),
        );
        assert_eq!(args, json!({"a":"1"}));
        let nested = format!(
            "{}{}",
            format!("{ELEMENT}x>").repeat(129),
            format!("{NAMESPACE}</x>").repeat(129)
        );
        assert!(element(&nested, 1).is_none());
    }

    #[test]
    fn function_name_quotes_undeclared_and_empty_calls() {
        for name in ["lookup", "'lookup'", "\"lookup\""] {
            let body = format!("{INVOKE}{name}>{INVOKE_END}");
            assert_eq!(
                MiniMaxXml::parse(&body, &[json!({"function":{"name":"lookup"}})]).unwrap(),
                vec![("lookup".into(), "{}".into())]
            );
            assert_eq!(
                MiniMaxXml::parse(&body, &[]).unwrap(),
                vec![("lookup".into(), "{}".into())]
            );
        }
        let body = format!("{INVOKE}search>{ELEMENT}n>3{NAMESPACE}</n>{INVOKE_END}");
        let tools = [
            json!({"function":{"name":"lookup","parameters":{"properties":{"n":{"type":"integer"}}}}}),
        ];
        assert_eq!(
            MiniMaxXml::parse(&body, &tools).unwrap(),
            vec![("search".into(), "{\"n\":\"3\"}".into())]
        );
        for name in ["", "''", "\"\""] {
            let body = format!("{INVOKE}{name}>{INVOKE_END}");
            assert!(MiniMaxXml::parse(&body, &tools).is_err());
        }
    }

    #[test]
    fn unclosed_minimax_invocations_recover_complete_elements_at_eos_or_tool_close() {
        use crate::output::{
            Input, ModelOutput, Termination,
            tagged::{OutputConfig, OutputStart, TaggedOutput},
        };
        use crate::server::output::Accumulator;

        let tools = vec![json!({"function":{"name":"lookup","parameters":{"properties":{
            "n":{"type":"integer"},
            "items":{"type":"array","items":{"type":"string"}}
        }}}})];
        let open = MiniMaxXml::OPEN;
        let close = MiniMaxXml::CLOSE;
        for (text, content, expected_calls) in [
            (
                format!("{open}\n{INVOKE}'lookup'>{ELEMENT}n>3{NAMESPACE}</n>\n"),
                None,
                vec![("lookup", json!({"n":3}))],
            ),
            (
                format!("{open}{INVOKE}'lookup'>{ELEMENT}items>{ELEMENT}item>café{NAMESPACE}</item>{NAMESPACE}</items>"),
                None,
                vec![("lookup", json!({"items":["café"]}))],
            ),
            (
                format!("{open}{INVOKE}'lookup'>{ELEMENT}n>3{NAMESPACE}</n>{close}Done."),
                Some("Done."),
                vec![("lookup", json!({"n":3}))],
            ),
            (
                format!("{open}{INVOKE}'lookup'>{ELEMENT}n>1{NAMESPACE}</n>{INVOKE_END}\n{INVOKE}'search'>{ELEMENT}q>7{NAMESPACE}</q>"),
                None,
                vec![("lookup", json!({"n":1})), ("search", json!({"q":"7"}))],
            ),
        ] {
            for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
                let mut parser = TaggedOutput::<MiniMaxXml>::new(OutputConfig {
                    structured: false,
                    start: OutputStart::Content,
                    tools: tools.clone(),
                });
                let mut output = Accumulator::new("minimax-eos".into());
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
        for invalid in [
            open.to_owned(),
            format!("{open}{close}"),
            format!("{open}{INVOKE}'lookup'>"),
            format!("{open}{INVOKE}'lookup'>{close}"),
            format!("{open}{INVOKE}'lookup'>{ELEMENT}n>3"),
            format!("{open}{INVOKE}'lookup'>{ELEMENT}n>3{NAMESPACE}</n>{ELEMENT}b>broken"),
            format!("{open}{INVOKE}'lookup'>{ELEMENT}n>3{NAMESPACE}</n>{NAMESPACE}</inv"),
            format!("{open}{INVOKE}'lookup'>{ELEMENT}n>1{NAMESPACE}</n>{INVOKE}'search'>{ELEMENT}q>2{NAMESPACE}</q>"),
        ] {
            let mut parser = TaggedOutput::<MiniMaxXml>::new(OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            });
            let pushed = parser.push(Input::Text(&invalid));
            assert!(
                pushed.is_err() || parser.finish(Termination::Eos).is_err(),
                "{invalid:?}"
            );
        }
        // Strict tool requires explicit `</invoke>`.
        let mut strict_parser = TaggedOutput::<MiniMaxXml>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: vec![json!({"function":{"name":"lookup","strict":true,"parameters":{
                "type":"object","additionalProperties":false,"required":["n"],
                "properties":{"n":{"type":"integer"}}
            }}})],
        });
        strict_parser
            .push(Input::Text(&format!(
                "{open}{INVOKE}'lookup'>{ELEMENT}n>3{NAMESPACE}</n>"
            )))
            .unwrap();
        assert!(strict_parser.finish(Termination::Eos).is_err());

        // Non-EOS termination causes always omit unclosed calls.
        for cause in [
            Termination::OutputLimit,
            Termination::UserStop,
            Termination::Cancelled,
            Termination::ExecutionError,
        ] {
            let mut parser = TaggedOutput::<MiniMaxXml>::new(OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            });
            parser
                .push(Input::Text(&format!(
                    "{open}{INVOKE}'lookup'>{ELEMENT}n>3{NAMESPACE}</n>"
                )))
                .unwrap();
            assert!(parser.finish(cause).unwrap().is_empty(), "{cause:?}");
        }
    }

    #[test]
    fn unconstrained_and_typeless_container_schemas_preserve_json_values() {
        let args = parse(
            &format!(
                "{ELEMENT}value>[\"user_input\"]{NAMESPACE}</value>\
                 {ELEMENT}plain>hello{NAMESPACE}</plain>\
                 {ELEMENT}empty_list>{NAMESPACE}</empty_list>"
            ),
            json!({
                "properties": {
                    "value": {},
                    "plain": {},
                    "empty_list": {"items": {"type": "integer"}}
                }
            }),
        );
        assert_eq!(
            args,
            json!({"value": ["user_input"], "plain": "hello", "empty_list": []})
        );
    }

    #[test]
    fn plain_closing_tool_tag_in_element_text_parses_without_matching_namespaced_closer() {
        use crate::output::{
            Input, ModelOutput, Termination,
            tagged::{OutputConfig, OutputStart, TaggedOutput},
        };
        use crate::server::output::Accumulator;

        let open = MiniMaxXml::OPEN;
        let close = MiniMaxXml::CLOSE;
        let text = format!(
            "{open}{INVOKE}'lookup'>{ELEMENT}q>grep </tool_call> pattern{NAMESPACE}</q>{INVOKE_END}{close}"
        );
        let tools = vec![json!({"function":{"name":"lookup","parameters":{"properties":{
            "q":{"type":"string"}
        }}}})];
        for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
            let mut parser = TaggedOutput::<MiniMaxXml>::new(OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            });
            let mut output = Accumulator::new("minimax-plain-close".into());
            for part in [&text[..split], &text[split..]] {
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
            assert_eq!(args, json!({"q": "grep </tool_call> pattern"}), "split {split}");
        }
    }

    #[test]
    fn local_schema_refs_guide_arrays_objects_and_scalars() {
        let args = parse(
            &format!(
                "{ELEMENT}zip>12345{NAMESPACE}</zip>\
                 {ELEMENT}ids>{ELEMENT}item>1{NAMESPACE}</item>{ELEMENT}item>2{NAMESPACE}</item>{NAMESPACE}</ids>\
                 {ELEMENT}empty>{NAMESPACE}</empty>\
                 {ELEMENT}meta>{ELEMENT}count>007{NAMESPACE}</count>{ELEMENT}code>009{NAMESPACE}</code>{NAMESPACE}</meta>\
                 {ELEMENT}merged>{ELEMENT}a>001{NAMESPACE}</a>{ELEMENT}b>002{NAMESPACE}</b>{NAMESPACE}</merged>\
                 {ELEMENT}allof_arr>{ELEMENT}item>010{NAMESPACE}</item>{ELEMENT}item>020{NAMESPACE}</item>{NAMESPACE}</allof_arr>\
                 {ELEMENT}allof_anyof_arr>{ELEMENT}item>010{NAMESPACE}</item>{NAMESPACE}</allof_anyof_arr>\
                 {ELEMENT}allof_anyof_obj>{ELEMENT}a>005{NAMESPACE}</a>{ELEMENT}b>006{NAMESPACE}</b>{NAMESPACE}</allof_anyof_obj>\
                 {ELEMENT}ref_allof>{ELEMENT}a>003{NAMESPACE}</a>{ELEMENT}count>004{NAMESPACE}</count>{NAMESPACE}</ref_allof>\
                 {ELEMENT}str_narrow>{NAMESPACE}</str_narrow>\
                 {ELEMENT}empty_allof_matrix>{ELEMENT}row>{ELEMENT}cell>001{NAMESPACE}</cell>{NAMESPACE}</row>{NAMESPACE}</empty_allof_matrix>\
                 {ELEMENT}empty_allof_arr>{ELEMENT}item>010{NAMESPACE}</item>{NAMESPACE}</empty_allof_arr>\
                 {ELEMENT}meta_allof_matrix>{ELEMENT}row>{ELEMENT}cell>001{NAMESPACE}</cell>{NAMESPACE}</row>{NAMESPACE}</meta_allof_matrix>\
                 {ELEMENT}meta_allof_obj>{ELEMENT}count>007{NAMESPACE}</count>{NAMESPACE}</meta_allof_obj>\
                 {ELEMENT}meta_ref_anyof>{ELEMENT}item>010{NAMESPACE}</item>{NAMESPACE}</meta_ref_anyof>\
                 {ELEMENT}opt_ref_empty_allof>{ELEMENT}count>007{NAMESPACE}</count>{NAMESPACE}</opt_ref_empty_allof>\
                 {ELEMENT}meta_ref_allof_anyof>{ELEMENT}count>007{NAMESPACE}</count>{NAMESPACE}</meta_ref_allof_anyof>\
                 {ELEMENT}narrow_ref_obj>{ELEMENT}a>007{NAMESPACE}</a>{NAMESPACE}</narrow_ref_obj>\
                 {ELEMENT}narrow_anyof_obj>{ELEMENT}a>007{NAMESPACE}</a>{NAMESPACE}</narrow_anyof_obj>\
                 {ELEMENT}narrow_sibling_anyof_obj>{ELEMENT}a>007{NAMESPACE}</a>{NAMESPACE}</narrow_sibling_anyof_obj>\
                 {ELEMENT}dead_const_anyof>{ELEMENT}count>007{NAMESPACE}</count>{ELEMENT}code>009{NAMESPACE}</code>{NAMESPACE}</dead_const_anyof>\
                 {ELEMENT}dead_allof_anyof>{ELEMENT}count>007{NAMESPACE}</count>{ELEMENT}code>009{NAMESPACE}</code>{NAMESPACE}</dead_allof_anyof>\
                 {ELEMENT}dead_ref_anyof>{ELEMENT}count>007{NAMESPACE}</count>{ELEMENT}code>009{NAMESPACE}</code>{NAMESPACE}</dead_ref_anyof>\
                 {ELEMENT}empty_props_wrapper>{ELEMENT}count>007{NAMESPACE}</count>{ELEMENT}code>009{NAMESPACE}</code>{NAMESPACE}</empty_props_wrapper>\
                 {ELEMENT}allof_empty_props_wrapper>{ELEMENT}count>007{NAMESPACE}</count>{ELEMENT}code>009{NAMESPACE}</code>{NAMESPACE}</allof_empty_props_wrapper>\
                 {ELEMENT}false_items_wrapper>{ELEMENT}item>010{NAMESPACE}</item>{NAMESPACE}</false_items_wrapper>\
                 {ELEMENT}standalone_empty_props>{NAMESPACE}</standalone_empty_props>\
                 {ELEMENT}standalone_false_addl>{NAMESPACE}</standalone_false_addl>\
                 {ELEMENT}standalone_false_items>{NAMESPACE}</standalone_false_items>\
                 {ELEMENT}standalone_empty_items>{NAMESPACE}</standalone_empty_items>\
                 {ELEMENT}standalone_empty_prefix>{NAMESPACE}</standalone_empty_prefix>"
            ),
            json!({
                "$defs": {
                    "Zip": {"type": "string"},
                    "Ids": {"type": "array", "items": {"type": "integer"}},
                    "Matrix": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}},
                    "IntItems": {"items": {"type": "integer"}},
                    "NonEmpty": {"minItems": 1},
                    "ArrOrObj": {"type": ["array", "object"]},
                    "Base": {
                        "type": "object",
                        "properties": {"a": {"type": "integer"}}
                    },
                    "Extra": {
                        "type": "object",
                        "properties": {"b": {"type": "string"}}
                    },
                    "Meta": {
                        "type": "object",
                        "properties": {
                            "count": {"type": "integer"},
                            "code": {"$ref": "#/$defs/Zip"}
                        }
                    },
                    "OptMeta": {"anyOf": [{"$ref": "#/$defs/Meta"}, {"type": "null"}]}
                },
                "properties": {
                    "zip": {"$ref": "#/$defs/Zip"},
                    "ids": {"$ref": "#/$defs/Ids"},
                    "empty": {"anyOf": [{"$ref": "#/$defs/Ids"}, {"type": "null"}]},
                    "meta": {"anyOf": [{"$ref": "#/$defs/Meta"}, {"type": "null"}]},
                    "merged": {"allOf": [{"$ref": "#/$defs/Base"}, {"$ref": "#/$defs/Extra"}]},
                    "allof_arr": {"allOf": [{"type": "array"}, {"$ref": "#/$defs/IntItems"}]},
                    "allof_anyof_arr": {
                        "allOf": [{"$ref": "#/$defs/IntItems"}],
                        "anyOf": [{"type": "array"}, {"type": "null"}]
                    },
                    "allof_anyof_obj": {
                        "allOf": [{"$ref": "#/$defs/Base"}, {"$ref": "#/$defs/Extra"}],
                        "anyOf": [{"type": "object"}, {"type": "null"}]
                    },
                    "ref_allof": {
                        "$ref": "#/$defs/Base",
                        "allOf": [{"properties": {"count": {"type": "integer"}}}]
                    },
                    "str_narrow": {"type": "string", "$ref": "#/$defs/Ids"},
                    "empty_allof_matrix": {
                        "allOf": [],
                        "anyOf": [{"$ref": "#/$defs/Matrix"}, {"type": "null"}]
                    },
                    "empty_allof_arr": {
                        "allOf": [],
                        "anyOf": [{"$ref": "#/$defs/Ids"}, {"type": "null"}]
                    },
                    "meta_allof_matrix": {
                        "allOf": [{"description": "nested integer matrix"}],
                        "anyOf": [{"$ref": "#/$defs/Matrix"}, {"type": "null"}]
                    },
                    "meta_allof_obj": {
                        "allOf": [{"description": "optional metadata"}],
                        "anyOf": [{"$ref": "#/$defs/Meta"}, {"type": "null"}]
                    },
                    "meta_ref_anyof": {
                        "$ref": "#/$defs/NonEmpty",
                        "anyOf": [{"$ref": "#/$defs/Ids"}, {"type": "null"}]
                    },
                    "opt_ref_empty_allof": {
                        "$ref": "#/$defs/OptMeta",
                        "allOf": []
                    },
                    "meta_ref_allof_anyof": {
                        "$ref": "#/$defs/NonEmpty",
                        "allOf": [{"anyOf": [{"$ref": "#/$defs/Meta"}, {"type": "null"}]}]
                    },
                    "narrow_ref_obj": {
                        "$ref": "#/$defs/ArrOrObj",
                        "allOf": [{"type": "object", "properties": {"a": {"type": "integer"}}}]
                    },
                    "narrow_anyof_obj": {
                        "allOf": [
                            {
                                "anyOf": [
                                    {"type": "array", "items": {"type": "integer"}},
                                    {"type": "object", "properties": {"a": {"type": "integer"}}}
                                ]
                            },
                            {"type": "object"}
                        ]
                    },
                    "narrow_sibling_anyof_obj": {
                        "anyOf": [
                            {"type": "array", "items": {"type": "integer"}},
                            {"type": "object", "properties": {"a": {"type": "integer"}}}
                        ],
                        "allOf": [{"type": "object"}]
                    },
                    "dead_const_anyof": {
                        "anyOf": [
                            {"const": "none", "properties": {"count": {"type": "string"}}},
                            {"$ref": "#/$defs/Meta"}
                        ]
                    },
                    "dead_allof_anyof": {
                        "anyOf": [
                            {
                                "allOf": [
                                    {"type": "string"},
                                    {"type": "object", "properties": {"count": {"type": "string"}}}
                                ]
                            },
                            {"$ref": "#/$defs/Meta"}
                        ]
                    },
                    "dead_ref_anyof": {
                        "anyOf": [
                            {"$ref": "#/$defs/Zip", "properties": {"count": {"type": "string"}}},
                            {"$ref": "#/$defs/Meta"}
                        ]
                    },
                    "empty_props_wrapper": {
                        "type": "object",
                        "properties": {},
                        "anyOf": [{"$ref": "#/$defs/Meta"}, {"type": "null"}]
                    },
                    "allof_empty_props_wrapper": {
                        "allOf": [{"type": "object", "properties": {}}],
                        "anyOf": [{"$ref": "#/$defs/Meta"}, {"type": "null"}]
                    },
                    "false_items_wrapper": {
                        "items": false,
                        "anyOf": [{"$ref": "#/$defs/Ids"}, {"type": "null"}]
                    },
                    "standalone_empty_props": {"properties": {}},
                    "standalone_false_addl": {"additionalProperties": false},
                    "standalone_false_items": {"items": false},
                    "standalone_empty_items": {"items": []},
                    "standalone_empty_prefix": {"prefixItems": []}
                }
            }),
        );
        assert_eq!(
            args,
            json!({
                "zip": "12345",
                "ids": [1, 2],
                "empty": [],
                "meta": {"count": 7, "code": "009"},
                "merged": {"a": 1, "b": "002"},
                "allof_arr": [10, 20],
                "allof_anyof_arr": [10],
                "allof_anyof_obj": {"a": 5, "b": "006"},
                "ref_allof": {"a": 3, "count": 4},
                "str_narrow": "",
                "empty_allof_matrix": [[1]],
                "empty_allof_arr": [10],
                "meta_allof_matrix": [[1]],
                "meta_allof_obj": {"count": 7},
                "meta_ref_anyof": [10],
                "opt_ref_empty_allof": {"count": 7},
                "meta_ref_allof_anyof": {"count": 7},
                "narrow_ref_obj": {"a": 7},
                "narrow_anyof_obj": {"a": 7},
                "narrow_sibling_anyof_obj": {"a": 7},
                "dead_const_anyof": {"count": 7, "code": "009"},
                "dead_allof_anyof": {"count": 7, "code": "009"},
                "dead_ref_anyof": {"count": 7, "code": "009"},
                "empty_props_wrapper": {"count": 7, "code": "009"},
                "allof_empty_props_wrapper": {"count": 7, "code": "009"},
                "false_items_wrapper": [10],
                "standalone_empty_props": {},
                "standalone_false_addl": {},
                "standalone_false_items": [],
                "standalone_empty_items": [],
                "standalone_empty_prefix": []
            })
        );

        // Root self-reference (`"#"`) resolves recursively, string-leaf diamond `$ref` DAGs
        // short-circuit via memoized `schema_type_mask`, and open-leaf `{}` diamond `$ref` DAGs
        // remain bounded by `MAX_SCHEMA_WORK` inside `container()`.
        let recursive = parse(
            &format!(
                "{ELEMENT}val>001{NAMESPACE}</val>{ELEMENT}child>{ELEMENT}val>002{NAMESPACE}</val>{NAMESPACE}</child>"
            ),
            json!({
                "type": "object",
                "properties": {
                    "val": {"type": "integer"},
                    "child": {"$ref": "#"}
                }
            }),
        );
        assert_eq!(recursive, json!({"val": 1, "child": {"val": 2}}));

        let mut defs = serde_json::Map::new();
        for i in 0..32 {
            let next = format!("#/$defs/n{}", i + 1);
            defs.insert(
                format!("n{i}"),
                json!({"anyOf": [{"$ref": next}, {"$ref": next}]}),
            );
            let next_open = format!("#/$defs/o{}", i + 1);
            defs.insert(
                format!("o{i}"),
                json!({"anyOf": [{"$ref": next_open}, {"$ref": next_open}]}),
            );
        }
        defs.insert("n32".into(), json!({"type": "string"}));
        defs.insert("o32".into(), json!({}));
        defs.insert(
            "Ids".into(),
            json!({"type": "array", "items": {"type": "integer"}}),
        );
        let exhaust_branches: Vec<Value> = (0..(crate::output::tagged::MAX_SCHEMA_WORK + 64))
            .map(|_| json!({"type": "string"}))
            .collect();
        let dag_schema = json!({
            "$defs": defs,
            "properties": {
                "x": {"$ref": "#/$defs/n0"},
                "mixed_dag": {"anyOf": [{"$ref": "#/$defs/n0"}, {"$ref": "#/$defs/Ids"}]},
                "open_dag": {"$ref": "#/$defs/o0"},
                "exhaust": {"anyOf": exhaust_branches},
                "zip": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}}
            }
        });
        let mut string_dag_work = crate::output::tagged::SchemaWork::new(Some(&dag_schema));
        assert_eq!(
            container(&dag_schema["properties"]["x"], &mut string_dag_work),
            None
        );
        assert!(!string_dag_work.is_exhausted());

        let mut mixed_dag_work = crate::output::tagged::SchemaWork::new(Some(&dag_schema));
        assert_eq!(
            container(&dag_schema["properties"]["mixed_dag"], &mut mixed_dag_work),
            Some(("array", &dag_schema["$defs"]["Ids"]))
        );
        assert!(!mixed_dag_work.is_exhausted());

        let mut work = crate::output::tagged::SchemaWork::new(Some(&dag_schema));
        assert_eq!(
            container(&dag_schema["properties"]["open_dag"], &mut work),
            None
        );
        assert!(work.is_exhausted());

        let invalid_type = json!({"type": 123, "properties": {"a": {"type": "integer"}}});
        let mut invalid_work = crate::output::tagged::SchemaWork::new(Some(&invalid_type));
        assert_eq!(container(&invalid_type, &mut invalid_work), None);
        assert!(!invalid_work.is_exhausted());

        // Non-empty text on `x` resolves via memoized schema_type_mask without calling container(),
        // mixed non-container diamond DAG + array union skips the non-container branch via its
        // memoized mask without exhausting budget, and budget-exhausting parameters (`exhaust`,
        // and `open_dag` as a container element) placed first never poison subsequent parameters.
        let dag = parse(
            &format!(
                "{ELEMENT}exhaust>123{NAMESPACE}</exhaust>\
                 {ELEMENT}x>456{NAMESPACE}</x>\
                 {ELEMENT}mixed_dag>{ELEMENT}item>1{NAMESPACE}</item>{NAMESPACE}</mixed_dag>\
                 {ELEMENT}zip>12345{NAMESPACE}</zip>\
                 {ELEMENT}tags>{ELEMENT}item>a{NAMESPACE}</item>{NAMESPACE}</tags>\
                 {ELEMENT}extra>99{NAMESPACE}</extra>"
            ),
            dag_schema.clone(),
        );
        assert_eq!(
            dag,
            json!({
                "exhaust": 123,
                "x": "456",
                "mixed_dag": [1],
                "zip": "12345",
                "tags": ["a"],
                "extra": "99"
            })
        );

        let dag_children = parse(
            &format!(
                "{ELEMENT}open_dag>{ELEMENT}item>1{NAMESPACE}</item>{NAMESPACE}</open_dag>\
                 {ELEMENT}zip>12345{NAMESPACE}</zip>\
                 {ELEMENT}tags>{ELEMENT}item>a{NAMESPACE}</item>{NAMESPACE}</tags>"
            ),
            dag_schema,
        );
        assert_eq!(
            dag_children,
            json!({"open_dag": {"item": 1}, "zip": "12345", "tags": ["a"]})
        );

        // Large $ref-free array (>12,000 elements) followed by string and array parameters.
        let n = 15_000;
        let mut body = String::with_capacity(n * 42 + 128);
        body.push_str(ELEMENT);
        body.push_str("ids>");
        for _ in 0..n {
            body.push_str(ELEMENT);
            body.push_str("item>1");
            body.push_str(NAMESPACE);
            body.push_str("</item>");
        }
        body.push_str(NAMESPACE);
        body.push_str("</ids>");
        body.push_str(&format!(
            "{ELEMENT}zip>12345{NAMESPACE}</zip>\
             {ELEMENT}tags>{ELEMENT}item>a{NAMESPACE}</item>{NAMESPACE}</tags>\
             {ELEMENT}extra>77{NAMESPACE}</extra>"
        ));
        let large = parse(
            &body,
            json!({
                "properties": {
                    "ids": {"type": "array", "items": {"type": "integer"}},
                    "zip": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}}
                }
            }),
        );
        let ids = large["ids"].as_array().unwrap();
        assert_eq!(ids.len(), n);
        assert_eq!(ids[0], json!(1));
        assert_eq!(ids[n - 1], json!(1));
        assert_eq!(large["zip"], json!("12345"));
        assert_eq!(large["tags"], json!(["a"]));
        assert_eq!(large["extra"], json!("77"));
    }
}
