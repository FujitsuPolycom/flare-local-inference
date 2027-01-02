/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Strict function tool schema admission, syntax-aware grammar composition, and
//! byte-grammar validation of completed arguments.

use super::{
    GrammarCompiler, MAX_GRAMMAR_BYTES, MAX_SCHEMA_DEPTH, MAX_SCHEMA_NODES, OutputEnvelope,
    RequestGrammar, TextGrammar, schema, validate_lark, validate_schema_nodes,
};
use crate::{AdmissionError, Error, Result, model::contract::ToolParserKind};
use llguidance::api::{GrammarWithLexer, TopLevelGrammar};
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};

const QWEN_FORBIDDEN_DELIMITERS: &[&str] = &[
    "</parameter>",
    "<parameter=",
    "</function>",
    "</tool_call>",
];

#[derive(Clone, Copy, Debug)]
pub(crate) enum ToolConstraint<'a> {
    Free,
    StrictSchema(&'a Value),
    CustomGrammar { syntax: &'a str, source: &'a str },
}

impl ToolConstraint<'_> {
    fn is_free(self) -> bool {
        matches!(self, Self::Free)
    }
}

pub(crate) fn compiles_custom_tool_grammar(kind: ToolParserKind, syntax: &str) -> bool {
    match kind {
        ToolParserKind::Dsml
        | ToolParserKind::QwenCoder
        | ToolParserKind::GlmArgumentTags
        | ToolParserKind::XmlFunctionElements
        | ToolParserKind::HyArgumentTags => matches!(syntax, "lark" | "regex"),
        ToolParserKind::TmlJson | ToolParserKind::DelimitedArgsJson => syntax == "regex",
        _ => false,
    }
}

pub(crate) fn compiles_forced_tool_choice(
    kind: ToolParserKind,
    has_lark_answer: bool,
    start: Option<crate::output::tagged::OutputStart>,
) -> bool {
    use crate::output::tagged::OutputStart;
    match kind {
        ToolParserKind::DelimitedArgsJson => true,
        ToolParserKind::QwenCoder
        | ToolParserKind::GlmArgumentTags
        | ToolParserKind::XmlFunctionElements
        | ToolParserKind::HyArgumentTags => !has_lark_answer,
        ToolParserKind::TmlJson | ToolParserKind::Atem => matches!(
            start,
            Some(
                OutputStart::RecipientHeader
                    | OutputStart::RecipientFrame
                    | OutputStart::Reasoning
            )
        ),
        ToolParserKind::Dsml => {
            !has_lark_answer
                && matches!(start, Some(OutputStart::Reasoning | OutputStart::Content))
        }
        _ => false,
    }
}

pub(crate) fn compiles_no_tool_choice(
    kind: ToolParserKind,
    envelope: Option<&OutputEnvelope>,
    dsml_token: Option<&(u32, String)>,
) -> bool {
    use crate::output::tagged::OutputStart;
    let Some(envelope) = envelope else {
        return false;
    };
    if envelope.tool_body_start {
        return false;
    }
    match kind {
        ToolParserKind::DelimitedArgsJson => envelope.delimited_args.as_ref().is_some_and(|d| {
            match d.start {
                OutputStart::Content => true,
                OutputStart::Reasoning => {
                    d.reasoning_open.is_some() && d.reasoning_close.is_some()
                }
                _ => false,
            }
        }),
        ToolParserKind::Dsml => dsml_token.is_some(),
        ToolParserKind::QwenCoder
        | ToolParserKind::GlmArgumentTags
        | ToolParserKind::HyArgumentTags => true,
        _ => false,
    }
}

pub(crate) struct StrictToolSpec<'a> {
    pub name: String,
    pub bare_alias: Option<String>,
    pub constraint: ToolConstraint<'a>,
}

pub(crate) struct ToolGrammarPlan<'a> {
    pub tools: Vec<StrictToolSpec<'a>>,
    pub syntax: Option<(ToolParserKind, usize, String)>,
    pub dsml_token: Option<(u32, String)>,
    pub allow_undeclared: bool,
    pub require_call: bool,
    pub single_call: bool,
}

pub(crate) enum AnswerConstraint<'a> {
    JsonObject,
    Json(&'a Value),
    Lark(&'a str),
}

pub(super) fn grammar_err(message: impl Into<String>) -> Error {
    Error::admission(AdmissionError::Grammar, message.into())
}

struct ArgumentTagDialect<'a> {
    prefix: &'a str,
    upper: &'a str,
    label: &'a str,
    key_open: &'a str,
    key_close: &'a str,
    val_open: &'a str,
    val_close: &'a str,
    call_close: &'a str,
    forbidden_closes: &'a [&'a str],
    always_emit_undeclared: bool,
}

const GLM_ARGUMENT_TAG_DIALECT: ArgumentTagDialect<'static> = ArgumentTagDialect {
    prefix: "glm",
    upper: "GLM",
    label: "GLM",
    key_open: "<arg_key>",
    key_close: "</arg_key>",
    val_open: "<arg_value>",
    val_close: "</arg_value>",
    call_close: "</tool_call>",
    forbidden_closes: &["</arg_value>", "</tool_call>"],
    always_emit_undeclared: true,
};

const HY_ARGUMENT_TAG_DIALECT: ArgumentTagDialect<'static> = ArgumentTagDialect {
    prefix: "hy",
    upper: "HY",
    label: "Hy",
    key_open: "<arg_key:opensource>",
    key_close: "</arg_key:opensource>",
    val_open: "<arg_value:opensource>",
    val_close: "</arg_value:opensource>",
    call_close: "</tool_call:opensource>",
    forbidden_closes: &[
        "</arg_value:opensource>",
        "</tool_call:opensource>",
        "</tool_calls:opensource>",
    ],
    always_emit_undeclared: false,
};

pub(crate) fn valid_wire_ident(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 256
        && !name.chars().any(|c| {
            c.is_control()
                || c.is_whitespace()
                || matches!(c, '"' | '\'' | '<' | '>' | '&' | '\\' | '\u{ff5c}')
        })
}

fn is_safe_atem_recipient(name: &str) -> bool {
    !name.is_empty()
        && !matches!(name, "self" | "user" | "commentary" | "tool")
        && !name.contains("<|")
        && !name.chars().any(|c| c.is_control() || c.is_whitespace())
}

#[cfg(test)]
pub(crate) fn validate_strict_tool_schema(
    compiler: &GrammarCompiler,
    tool_name: &str,
    schema: &Value,
) -> Result<TextGrammar> {
    validate_strict_tool_schema_with_raw(compiler, tool_name, schema, None)
}

pub(crate) fn validate_strict_tool_schema_with_raw(
    compiler: &GrammarCompiler,
    tool_name: &str,
    schema: &Value,
    raw_schema: Option<&str>,
) -> Result<TextGrammar> {
    if !valid_wire_ident(tool_name) {
        return Err(grammar_err(format!(
            "strict tool {tool_name:?} name contains characters unsupported by tool wire framing"
        )));
    }
    if schema.to_string().len() > MAX_GRAMMAR_BYTES {
        return Err(grammar_err(format!(
            "strict tool {tool_name:?} JSON schema exceeds {MAX_GRAMMAR_BYTES} bytes"
        )));
    }
    let root = schema.as_object().ok_or_else(|| {
        grammar_err(format!(
            "strict tool {tool_name:?} parameters schema $ must be a JSON object"
        ))
    })?;
    if root.get("type") != Some(&Value::String("object".into())) {
        return Err(grammar_err(format!(
            "strict tool {tool_name:?} parameters schema $ must declare \"type\": \"object\""
        )));
    }
    for forbidden in ["anyOf", "oneOf", "allOf", "not", "$ref"] {
        if root.contains_key(forbidden) {
            return Err(grammar_err(format!(
                "strict tool {tool_name:?} parameters schema $ cannot use root {forbidden}"
            )));
        }
    }

    let mut nodes = 0usize;
    let mut seen_patterns = HashSet::new();
    let mut validated_refs = HashSet::new();
    validated_refs.insert("#".to_owned());

    let raw_tree = raw_schema
        .map(|raw| {
            RawJson::parse(raw).ok_or_else(|| {
                grammar_err(format!(
                    "strict tool {tool_name:?} parameters schema $ failed raw JSON scan"
                ))
            })
        })
        .transpose()?;

    validate_strict_node(
        compiler,
        tool_name,
        root,
        schema,
        raw_tree.as_ref(),
        raw_tree.as_ref(),
        "$",
        0,
        &mut nodes,
        &mut HashSet::new(),
        &mut validated_refs,
        &mut seen_patterns,
    )?;

    for defs_key in ["$defs", "definitions"] {
        if let Some(defs_val) = root.get(defs_key) {
            let defs_obj = defs_val.as_object().ok_or_else(|| {
                grammar_err(format!(
                    "strict tool {tool_name:?} schema $/{defs_key} must be a JSON object"
                ))
            })?;
            let raw_defs = raw_tree
                .as_ref()
                .map(|raw_root| {
                    raw_root
                        .as_object()
                        .and_then(|fields| fields.get(defs_key))
                        .and_then(RawJson::as_object)
                        .ok_or_else(|| {
                            grammar_err(format!(
                                "strict tool {tool_name:?} schema $/{defs_key} missing in raw JSON"
                            ))
                        })
                })
                .transpose()?;
            for (def_name, def_schema) in defs_obj {
                if def_name.is_empty() {
                    return Err(grammar_err(format!(
                        "strict tool {tool_name:?} schema $/{defs_key}/{def_name:?} has an invalid definition name"
                    )));
                }
                let def_obj = def_schema.as_object().ok_or_else(|| {
                    grammar_err(format!(
                        "strict tool {tool_name:?} schema $/{defs_key}/{def_name} must be a JSON object"
                    ))
                })?;
                let raw_def = raw_defs
                    .map(|defs| {
                        defs.get(def_name).ok_or_else(|| {
                            grammar_err(format!(
                                "strict tool {tool_name:?} schema $/{defs_key}/{def_name} missing in raw JSON"
                            ))
                        })
                    })
                    .transpose()?;
                let escaped = def_name.replace('~', "~0").replace('/', "~1");
                let canonical = format!("#/{defs_key}/{escaped}");
                let mut unguarded = HashSet::new();
                unguarded.insert(canonical.clone());
                validated_refs.insert(canonical);
                validate_strict_node(
                    compiler,
                    tool_name,
                    def_obj,
                    schema,
                    raw_tree.as_ref(),
                    raw_def,
                    &format!("$/{defs_key}/{def_name}"),
                    1,
                    &mut nodes,
                    &mut unguarded,
                    &mut validated_refs,
                    &mut seen_patterns,
                )?;
            }
        }
    }

    check_unguarded_ref_cycles(tool_name, schema)?;
    compiler.compile_json_schema_text(schema)
}

const SUPPORTED_KEYS: &[&str] = &[
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "prefixItems",
    "minItems",
    "maxItems",
    "enum",
    "const",
    "anyOf",
    "$ref",
    "$defs",
    "definitions",
    "description",
    "title",
    "default",
    "$schema",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "pattern",
];

fn unsupported_strict_literal(value: &Value) -> bool {
    const LIMIT: u64 = 1 << 53;

    match value {
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                u >= LIMIT
            } else if let Some(i) = n.as_i64() {
                i.unsigned_abs() >= LIMIT
            } else {
                n.as_f64()
                    .is_some_and(|f| !f.is_finite() || f.abs() >= LIMIT as f64)
            }
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_strict_node(
    compiler: &GrammarCompiler,
    tool_name: &str,
    obj: &Map<String, Value>,
    root_schema: &Value,
    raw_root: Option<&RawJson<'_>>,
    raw_node: Option<&RawJson<'_>>,
    path: &str,
    depth: usize,
    nodes: &mut usize,
    unguarded_refs: &mut HashSet<String>,
    validated_refs: &mut HashSet<String>,
    seen_patterns: &mut HashSet<String>,
) -> Result<()> {
    *nodes += 1;
    if depth > MAX_SCHEMA_DEPTH || *nodes > MAX_SCHEMA_NODES {
        return Err(grammar_err(format!(
            "strict tool {tool_name:?} schema exceeds depth or node limits at {path}"
        )));
    }
    for key in obj.keys() {
        if !SUPPORTED_KEYS.contains(&key.as_str()) {
            return Err(grammar_err(format!(
                "strict tool {tool_name:?} schema uses unsupported keyword {key:?} at {path}"
            )));
        }
    }
    if depth > 0 && (obj.contains_key("$defs") || obj.contains_key("definitions")) {
        return Err(grammar_err(format!(
            "strict tool {tool_name:?} schema {path} may only declare $defs/definitions at the root"
        )));
    }

    if let Some(ref_val) = obj.get("$ref") {
        let target = ref_val.as_str().ok_or_else(|| {
            grammar_err(format!(
                "strict tool {tool_name:?} schema {path}/$ref must be a string"
            ))
        })?;
        for k in obj.keys() {
            if !matches!(k.as_str(), "$ref" | "description" | "title" | "default") {
                return Err(grammar_err(format!(
                    "strict tool {tool_name:?} schema {path} cannot combine $ref with {k:?}"
                )));
            }
        }
        let resolved = resolve_ref_value(root_schema, target).ok_or_else(|| {
            grammar_err(format!(
                "strict tool {tool_name:?} schema {path}/$ref {target:?} must resolve to #, #/$defs/<name>, or #/definitions/<name>"
            ))
        })?;
        let target_obj = resolved.as_object().ok_or_else(|| {
            grammar_err(format!(
                "strict tool {tool_name:?} schema {path}/$ref target {target:?} must be an object"
            ))
        })?;
        if !unguarded_refs.insert(target.to_owned()) {
            return Err(grammar_err(format!(
                "strict tool {tool_name:?} schema contains cyclic unguarded $ref {target:?} at {path}"
            )));
        }
        if validated_refs.insert(target.to_owned()) {
            let raw_target = raw_root
                .map(|root_raw| {
                    resolve_raw_ref(root_raw, target).ok_or_else(|| {
                        grammar_err(format!(
                            "strict tool {tool_name:?} schema {path}/$ref {target:?} failed raw JSON resolution"
                        ))
                    })
                })
                .transpose()?;
            validate_strict_node(
                compiler,
                tool_name,
                target_obj,
                root_schema,
                raw_root,
                raw_target,
                target,
                depth + 1,
                nodes,
                unguarded_refs,
                validated_refs,
                seen_patterns,
            )?;
        }
        unguarded_refs.remove(target);
        return Ok(());
    }

    if let Some(any_of) = obj.get("anyOf") {
        let branches = any_of.as_array().filter(|b| !b.is_empty()).ok_or_else(|| {
            grammar_err(format!(
                "strict tool {tool_name:?} schema {path}/anyOf must be a nonempty array"
            ))
        })?;
        for k in obj.keys() {
            if !matches!(
                k.as_str(),
                "anyOf" | "description" | "title" | "default" | "$defs" | "definitions" | "$schema"
            ) {
                return Err(grammar_err(format!(
                    "strict tool {tool_name:?} schema {path} cannot combine anyOf with {k:?}"
                )));
            }
        }
        let raw_branches = raw_node
            .map(|raw| {
                raw.as_object()
                    .and_then(|fields| fields.get("anyOf"))
                    .and_then(RawJson::as_array)
                    .ok_or_else(|| {
                        grammar_err(format!(
                            "strict tool {tool_name:?} schema {path}/anyOf missing in raw JSON"
                        ))
                    })
            })
            .transpose()?;
        for (i, branch) in branches.iter().enumerate() {
            let b_obj = branch.as_object().ok_or_else(|| {
                grammar_err(format!(
                    "strict tool {tool_name:?} schema {path}/anyOf/{i} must be a JSON object"
                ))
            })?;
            let raw_branch = raw_branches
                .map(|items| {
                    items.get(i).ok_or_else(|| {
                        grammar_err(format!(
                            "strict tool {tool_name:?} schema {path}/anyOf/{i} missing in raw JSON"
                        ))
                    })
                })
                .transpose()?;
            validate_strict_node(
                compiler,
                tool_name,
                b_obj,
                root_schema,
                raw_root,
                raw_branch,
                &format!("{path}/anyOf/{i}"),
                depth + 1,
                nodes,
                unguarded_refs,
                validated_refs,
                seen_patterns,
            )?;
        }
        return Ok(());
    }

    if obj.contains_key("enum") || obj.contains_key("const") {
        let literal = if obj.contains_key("const") {
            "const"
        } else {
            "enum"
        };
        if let Some(key) = obj.keys().find(|k| {
            k.as_str() != literal
                && !matches!(k.as_str(), "type" | "description" | "title" | "default")
        }) {
            return Err(grammar_err(format!(
                "strict tool {tool_name:?} schema {path} cannot combine {literal} with {key}"
            )));
        }
        let kinds = declared_types(tool_name, obj, path)?;
        if !kinds.is_empty()
            && obj
                .get("const")
                .into_iter()
                .chain(
                    obj.get("enum")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten(),
                )
                .any(|v| !kinds.iter().any(|kind| value_matches_kind(v, kind)))
        {
            return Err(grammar_err(format!(
                "strict tool {tool_name:?} schema {path} contains a literal outside its declared type"
            )));
        }
    }
    if let Some(c) = obj.get("const") {
        if c.is_object() || c.is_array() {
            return Err(grammar_err(format!(
                "strict tool {tool_name:?} schema {path}/const must be a JSON scalar"
            )));
        }
        if unsupported_strict_literal(c) {
            return Err(grammar_err(format!(
                "strict tool {tool_name:?} schema {path}/const contains a number outside the exact 53-bit integer range"
            )));
        }
        return Ok(());
    }

    if let Some(en) = obj.get("enum") {
        let vals = en.as_array().filter(|a| !a.is_empty()).ok_or_else(|| {
            grammar_err(format!(
                "strict tool {tool_name:?} schema {path}/enum must be a nonempty array"
            ))
        })?;
        for v in vals {
            if v.is_object() || v.is_array() {
                return Err(grammar_err(format!(
                    "strict tool {tool_name:?} schema {path}/enum entries must be JSON scalars"
                )));
            }
            if unsupported_strict_literal(v) {
                return Err(grammar_err(format!(
                    "strict tool {tool_name:?} schema {path}/enum contains a number outside the exact 53-bit integer range"
                )));
            }
        }
        return Ok(());
    }

    let kinds = declared_types(tool_name, obj, path)?;
    if kinds.is_empty() {
        return Err(grammar_err(format!(
            "strict tool {tool_name:?} schema {path} must specify type, anyOf, enum, const, or $ref"
        )));
    }
    let raw_fields = raw_node
        .map(|raw| {
            raw.as_object().ok_or_else(|| {
                grammar_err(format!(
                    "strict tool {tool_name:?} schema {path} must be a JSON object in raw JSON"
                ))
            })
        })
        .transpose()?;

    if kinds.contains(&"object") {
        if obj.get("additionalProperties") != Some(&Value::Bool(false)) {
            return Err(grammar_err(format!(
                "strict tool {tool_name:?} object schema at {path} must set \"additionalProperties\": false"
            )));
        }
        let empty_props = Map::new();
        let props = match obj.get("properties") {
            Some(v) => v.as_object().ok_or_else(|| {
                grammar_err(format!(
                    "strict tool {tool_name:?} schema {path}/properties must be an object"
                ))
            })?,
            None => &empty_props,
        };
        let req_list = match obj.get("required") {
            Some(v) => v.as_array().ok_or_else(|| {
                grammar_err(format!(
                    "strict tool {tool_name:?} schema {path}/required must be an array"
                ))
            })?,
            None if props.is_empty() => &Vec::new(),
            None => {
                return Err(grammar_err(format!(
                    "strict tool {tool_name:?} object schema at {path} must list all properties in \"required\""
                )));
            }
        };
        let mut req_seen = HashSet::with_capacity(req_list.len());
        for entry in req_list {
            let name = entry.as_str().ok_or_else(|| {
                grammar_err(format!(
                    "strict tool {tool_name:?} schema {path}/required entries must be strings"
                ))
            })?;
            if !req_seen.insert(name) {
                return Err(grammar_err(format!(
                    "strict tool {tool_name:?} schema {path}/required duplicates {name:?}"
                )));
            }
            if !props.contains_key(name) {
                return Err(grammar_err(format!(
                    "strict tool {tool_name:?} schema {path}/required references undeclared property {name:?}"
                )));
            }
        }
        if req_seen.len() != props.len() {
            return Err(grammar_err(format!(
                "strict tool {tool_name:?} strict object schema at {path} must require every declared property"
            )));
        }
        let raw_props = if props.is_empty() {
            None
        } else {
            raw_fields
                .map(|fields| {
                    fields
                        .get("properties")
                        .and_then(RawJson::as_object)
                        .ok_or_else(|| {
                            grammar_err(format!(
                                "strict tool {tool_name:?} schema {path}/properties missing in raw JSON"
                            ))
                        })
                })
                .transpose()?
        };
        for (prop_name, prop_schema) in props {
            if prop_name.contains(['<', '>']) || prop_name.chars().any(char::is_whitespace) {
                return Err(grammar_err(format!(
                    "strict tool {tool_name:?} property {prop_name:?} at {path} contains a delimiter that function-tag syntax cannot carry"
                )));
            }
            if depth == 0 && !valid_wire_ident(prop_name) {
                return Err(grammar_err(format!(
                    "strict tool {tool_name:?} top-level property {prop_name:?} contains unsupported delimiter characters"
                )));
            }
            let prop_obj = prop_schema.as_object().ok_or_else(|| {
                grammar_err(format!(
                    "strict tool {tool_name:?} schema {path}/properties/{prop_name} must be an object"
                ))
            })?;
            let raw_prop = raw_props
                .map(|raw_map| {
                    raw_map.get(prop_name).ok_or_else(|| {
                        grammar_err(format!(
                            "strict tool {tool_name:?} schema {path}/properties/{prop_name} missing in raw JSON"
                        ))
                    })
                })
                .transpose()?;
            // Entering an object property guards recursive references.
            let mut child_unguarded = HashSet::new();
            validate_strict_node(
                compiler,
                tool_name,
                prop_obj,
                root_schema,
                raw_root,
                raw_prop,
                &format!("{path}/properties/{prop_name}"),
                depth + 1,
                nodes,
                &mut child_unguarded,
                validated_refs,
                seen_patterns,
            )?;
        }
    } else if obj.contains_key("properties")
        || obj.contains_key("required")
        || obj.contains_key("additionalProperties")
    {
        return Err(grammar_err(format!(
            "strict tool {tool_name:?} non-object schema at {path} cannot declare object keywords"
        )));
    }

    if kinds.contains(&"array") {
        let min_items = opt_u64(tool_name, obj, "minItems", path)?;
        let max_items = opt_u64(tool_name, obj, "maxItems", path)?;
        if let (Some(mn), Some(mx)) = (min_items, max_items)
            && mn > mx
        {
            return Err(grammar_err(format!(
                "strict tool {tool_name:?} schema {path} has minItems > maxItems"
            )));
        }
        let has_prefix = if let Some(prefix_val) = obj.get("prefixItems") {
            let arr = prefix_val
                .as_array()
                .filter(|a| !a.is_empty())
                .ok_or_else(|| {
                    grammar_err(format!(
                        "strict tool {tool_name:?} schema {path}/prefixItems must be a nonempty array"
                    ))
                })?;
            let raw_prefix = raw_fields
                .map(|fields| {
                    fields
                        .get("prefixItems")
                        .and_then(RawJson::as_array)
                        .ok_or_else(|| {
                            grammar_err(format!(
                                "strict tool {tool_name:?} schema {path}/prefixItems missing in raw JSON"
                            ))
                        })
                })
                .transpose()?;
            for (i, elem) in arr.iter().enumerate() {
                let elem_obj = elem.as_object().ok_or_else(|| {
                    grammar_err(format!(
                        "strict tool {tool_name:?} schema {path}/prefixItems/{i} must be an object"
                    ))
                })?;
                let raw_elem = raw_prefix
                    .map(|items| {
                        items.get(i).ok_or_else(|| {
                            grammar_err(format!(
                                "strict tool {tool_name:?} schema {path}/prefixItems/{i} missing in raw JSON"
                            ))
                        })
                    })
                    .transpose()?;
                let mut child_unguarded = HashSet::new();
                validate_strict_node(
                    compiler,
                    tool_name,
                    elem_obj,
                    root_schema,
                    raw_root,
                    raw_elem,
                    &format!("{path}/prefixItems/{i}"),
                    depth + 1,
                    nodes,
                    &mut child_unguarded,
                    validated_refs,
                    seen_patterns,
                )?;
            }
            true
        } else {
            false
        };
        match obj.get("items") {
            Some(Value::Bool(false)) if has_prefix => {}
            Some(item_val) => {
                let item_obj = item_val.as_object().ok_or_else(|| {
                    grammar_err(format!(
                        "strict tool {tool_name:?} schema {path}/items must be a schema object"
                    ))
                })?;
                let raw_item = raw_fields
                    .map(|fields| {
                        fields.get("items").ok_or_else(|| {
                            grammar_err(format!(
                                "strict tool {tool_name:?} schema {path}/items missing in raw JSON"
                            ))
                        })
                    })
                    .transpose()?;
                let mut child_unguarded = HashSet::new();
                validate_strict_node(
                    compiler,
                    tool_name,
                    item_obj,
                    root_schema,
                    raw_root,
                    raw_item,
                    &format!("{path}/items"),
                    depth + 1,
                    nodes,
                    &mut child_unguarded,
                    validated_refs,
                    seen_patterns,
                )?;
            }
            None if has_prefix
                && max_items.is_some_and(|limit| {
                    limit <= obj["prefixItems"].as_array().unwrap().len() as u64
                }) => {}
            None => {
                return Err(grammar_err(format!(
                    "strict tool {tool_name:?} array schema at {path} must constrain every element with items or a bounded tuple"
                )));
            }
        }
    }

    if kinds.contains(&"string") {
        let min_len = opt_u64(tool_name, obj, "minLength", path)?;
        let max_len = opt_u64(tool_name, obj, "maxLength", path)?;
        if let (Some(mn), Some(mx)) = (min_len, max_len)
            && mn > mx
        {
            return Err(grammar_err(format!(
                "strict tool {tool_name:?} schema {path} has minLength > maxLength"
            )));
        }
        if let Some(pat_val) = obj.get("pattern") {
            let pat = pat_val.as_str().filter(|p| !p.is_empty()).ok_or_else(|| {
                grammar_err(format!(
                    "strict tool {tool_name:?} schema {path}/pattern must be a nonempty string"
                ))
            })?;
            if !seen_patterns.contains(pat) {
                compiler.compile_text("regex", &unanchored_regex(pat))?;
                seen_patterns.insert(pat.to_owned());
            }
        }
    }

    if kinds.contains(&"integer") || kinds.contains(&"number") {
        validate_exact_numeric_bounds(tool_name, path, &kinds, obj, raw_fields)?;
        if let Some(v) = obj.get("multipleOf")
            && v.as_f64().filter(|m| *m > 0.0).is_none()
        {
            return Err(grammar_err(format!(
                "strict tool {tool_name:?} schema {path}/multipleOf must be a positive number"
            )));
        }
    }

    Ok(())
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct ExactDecimal {
    negative: bool,
    digits: String,
    exp10: i128,
}

impl ExactDecimal {
    fn parse(raw: &str) -> Option<Self> {
        let s = raw.trim();
        let bytes = s.as_bytes();
        let mut i = 0usize;
        let negative = if bytes.get(i) == Some(&b'-') {
            i += 1;
            true
        } else {
            false
        };
        let int_start = i;
        match *bytes.get(i)? {
            b'0' => i += 1,
            b'1'..=b'9' => {
                i += 1;
                while bytes.get(i).is_some_and(u8::is_ascii_digit) {
                    i += 1;
                }
            }
            _ => return None,
        }
        let int_digits = &s[int_start..i];
        let frac_digits = if bytes.get(i) == Some(&b'.') {
            i += 1;
            let frac_start = i;
            while bytes.get(i).is_some_and(u8::is_ascii_digit) {
                i += 1;
            }
            if i == frac_start {
                return None;
            }
            &s[frac_start..i]
        } else {
            ""
        };
        let parsed_exp = if matches!(bytes.get(i), Some(b'e' | b'E')) {
            i += 1;
            let exp_neg = match bytes.get(i) {
                Some(b'-') => {
                    i += 1;
                    true
                }
                Some(b'+') => {
                    i += 1;
                    false
                }
                _ => false,
            };
            let exp_start = i;
            while bytes.get(i).is_some_and(u8::is_ascii_digit) {
                i += 1;
            }
            if i == exp_start {
                return None;
            }
            let mut exp_mag: i128 = 0;
            for &b in &bytes[exp_start..i] {
                exp_mag = exp_mag.checked_mul(10)?.checked_add(i128::from(b - b'0'))?;
            }
            if exp_neg {
                exp_mag.checked_neg()?
            } else {
                exp_mag
            }
        } else {
            0i128
        };
        if i != bytes.len() {
            return None;
        }
        let mut all_digits = String::with_capacity(int_digits.len() + frac_digits.len());
        all_digits.push_str(int_digits);
        all_digits.push_str(frac_digits);
        let trimmed = all_digits.trim_start_matches('0');
        if trimmed.is_empty() {
            return Some(Self {
                negative: false,
                digits: String::new(),
                exp10: 0,
            });
        }
        let trimmed_end = trimmed.trim_end_matches('0');
        let trailing_zeros = (trimmed.len() - trimmed_end.len()) as i128;
        let exp10 = parsed_exp
            .checked_sub(frac_digits.len() as i128)?
            .checked_add(trailing_zeros)?;
        Some(Self {
            negative,
            digits: trimmed_end.to_owned(),
            exp10,
        })
    }

    fn neg_u128_to_i128(mag: u128) -> Option<i128> {
        if mag == (i128::MAX as u128) + 1 {
            Some(i128::MIN)
        } else {
            i128::try_from(mag).ok().map(|v| -v)
        }
    }

    fn exact_int_i128(&self) -> Option<i128> {
        if self.digits.is_empty() {
            return Some(0);
        }
        if self.exp10 < 0 || self.exp10 > 39 {
            return None;
        }
        let mut mag: u128 = 0;
        for b in self.digits.bytes() {
            mag = mag.checked_mul(10)?.checked_add(u128::from(b - b'0'))?;
        }
        for _ in 0..self.exp10 {
            mag = mag.checked_mul(10)?;
        }
        if self.negative {
            Self::neg_u128_to_i128(mag)
        } else {
            i128::try_from(mag).ok()
        }
    }

    fn floor_i128(&self) -> Option<i128> {
        if self.digits.is_empty() || self.exp10 >= 0 {
            return self.exact_int_i128();
        }
        let frac_len = self.exp10.unsigned_abs();
        if frac_len >= self.digits.len() as u128 {
            return Some(if self.negative { -1 } else { 0 });
        }
        let int_len = self.digits.len() - (frac_len as usize);
        let mag: u128 = self.digits[..int_len].parse().ok()?;
        if self.negative {
            Self::neg_u128_to_i128(mag.checked_add(1)?)
        } else {
            i128::try_from(mag).ok()
        }
    }

    fn ceil_i128(&self) -> Option<i128> {
        if self.digits.is_empty() || self.exp10 >= 0 {
            return self.exact_int_i128();
        }
        let frac_len = self.exp10.unsigned_abs();
        if frac_len >= self.digits.len() as u128 {
            return Some(if self.negative { 0 } else { 1 });
        }
        let int_len = self.digits.len() - (frac_len as usize);
        let mag: u128 = self.digits[..int_len].parse().ok()?;
        if self.negative {
            Self::neg_u128_to_i128(mag)
        } else {
            i128::try_from(mag.checked_add(1)?).ok()
        }
    }
}

enum RawJson<'a> {
    Object(HashMap<String, RawJson<'a>>),
    Array(Vec<RawJson<'a>>),
    Number(&'a str),
    Other,
}

impl<'a> RawJson<'a> {
    /// Single-pass iterative scan of `serde_json`-validated JSON text into a
    /// structural tree preserving raw numeric tokens with last-key-wins object
    /// semantics matching `serde_json::Value`.
    fn parse(raw: &'a str) -> Option<Self> {
        enum Frame<'a> {
            Object {
                map: HashMap<String, RawJson<'a>>,
                key: Option<String>,
            },
            Array(Vec<RawJson<'a>>),
        }

        let bytes = raw.as_bytes();
        let mut pos = skip_json_ws(bytes, 0);
        let mut stack: Vec<Frame<'a>> = Vec::new();

        loop {
            pos = skip_json_ws(bytes, pos);
            let mut value = match *bytes.get(pos)? {
                b'{' => {
                    pos = skip_json_ws(bytes, pos + 1);
                    if bytes.get(pos) == Some(&b'}') {
                        pos += 1;
                        RawJson::Object(HashMap::new())
                    } else {
                        let key_end = skip_json_string(bytes, pos)?;
                        let key: String = serde_json::from_str(&raw[pos..key_end]).ok()?;
                        pos = skip_json_ws(bytes, key_end);
                        if bytes.get(pos) != Some(&b':') {
                            return None;
                        }
                        pos += 1;
                        stack.push(Frame::Object {
                            map: HashMap::new(),
                            key: Some(key),
                        });
                        continue;
                    }
                }
                b'[' => {
                    pos = skip_json_ws(bytes, pos + 1);
                    if bytes.get(pos) == Some(&b']') {
                        pos += 1;
                        RawJson::Array(Vec::new())
                    } else {
                        stack.push(Frame::Array(Vec::new()));
                        continue;
                    }
                }
                b'"' => {
                    pos = skip_json_string(bytes, pos)?;
                    RawJson::Other
                }
                b'-' | b'0'..=b'9' => {
                    let start = pos;
                    let end = skip_json_scalar(bytes, start)?;
                    pos = end;
                    RawJson::Number(&raw[start..end])
                }
                _ => {
                    pos = skip_json_scalar(bytes, pos)?;
                    RawJson::Other
                }
            };

            loop {
                let Some(top) = stack.last_mut() else {
                    return (skip_json_ws(bytes, pos) == bytes.len()).then_some(value);
                };
                match top {
                    Frame::Object { map, key } => {
                        let k = key.take()?;
                        map.insert(k, value);
                        pos = skip_json_ws(bytes, pos);
                        match *bytes.get(pos)? {
                            b',' => {
                                pos = skip_json_ws(bytes, pos + 1);
                                let key_end = skip_json_string(bytes, pos)?;
                                let next_key: String =
                                    serde_json::from_str(&raw[pos..key_end]).ok()?;
                                pos = skip_json_ws(bytes, key_end);
                                if bytes.get(pos) != Some(&b':') {
                                    return None;
                                }
                                pos += 1;
                                *key = Some(next_key);
                                break;
                            }
                            b'}' => {
                                pos += 1;
                                let Some(Frame::Object { map, .. }) = stack.pop() else {
                                    return None;
                                };
                                value = RawJson::Object(map);
                            }
                            _ => return None,
                        }
                    }
                    Frame::Array(items) => {
                        items.push(value);
                        pos = skip_json_ws(bytes, pos);
                        match *bytes.get(pos)? {
                            b',' => {
                                pos += 1;
                                break;
                            }
                            b']' => {
                                pos += 1;
                                let Some(Frame::Array(items)) = stack.pop() else {
                                    return None;
                                };
                                value = RawJson::Array(items);
                            }
                            _ => return None,
                        }
                    }
                }
            }
        }
    }

    fn as_object(&self) -> Option<&HashMap<String, RawJson<'a>>> {
        match self {
            RawJson::Object(map) => Some(map),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[RawJson<'a>]> {
        match self {
            RawJson::Array(items) => Some(items),
            _ => None,
        }
    }

    fn as_number_token(&self) -> Option<&'a str> {
        match self {
            RawJson::Number(tok) => Some(tok),
            _ => None,
        }
    }
}

fn skip_json_ws(bytes: &[u8], mut i: usize) -> usize {
    while matches!(bytes.get(i), Some(b' ' | b'\t' | b'\r' | b'\n')) {
        i += 1;
    }
    i
}

fn skip_json_string(bytes: &[u8], start: usize) -> Option<usize> {
    if bytes.get(start) != Some(&b'"') {
        return None;
    }
    let mut i = start + 1;
    while let Some(&b) = bytes.get(i) {
        match b {
            b'"' => return Some(i + 1),
            b'\\' => i = i.checked_add(2)?,
            _ => i += 1,
        }
    }
    None
}

fn skip_json_scalar(bytes: &[u8], start: usize) -> Option<usize> {
    let mut pos = start;
    while let Some(&b) = bytes.get(pos) {
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n' | b',' | b'}' | b']') {
            break;
        }
        pos += 1;
    }
    (pos > start).then_some(pos)
}

fn skip_json_value(bytes: &[u8], start: usize) -> Option<usize> {
    let i = skip_json_ws(bytes, start);
    match *bytes.get(i)? {
        b'"' => skip_json_string(bytes, i),
        b'{' | b'[' => {
            let mut depth = 1usize;
            let mut pos = i + 1;
            while depth > 0 {
                match *bytes.get(pos)? {
                    b'"' => pos = skip_json_string(bytes, pos)?,
                    b'{' | b'[' => {
                        depth += 1;
                        pos += 1;
                    }
                    b'}' | b']' => {
                        depth -= 1;
                        pos += 1;
                    }
                    _ => pos += 1,
                }
            }
            Some(pos)
        }
        _ => skip_json_scalar(bytes, i),
    }
}

/// Scans top-level fields of a JSON object that has already been validated by
/// `serde_json`, unescaping keys and keeping the last occurrence on duplicate
/// keys to match `serde_json::Value`.
pub(crate) fn raw_json_object_fields(raw: &str) -> Option<HashMap<String, &str>> {
    let s = raw.trim();
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'{') {
        return None;
    }
    let mut map = HashMap::new();
    let mut pos = skip_json_ws(bytes, 1);
    if bytes.get(pos) == Some(&b'}') {
        return (skip_json_ws(bytes, pos + 1) == bytes.len()).then_some(map);
    }
    loop {
        let key_end = skip_json_string(bytes, pos)?;
        let key: String = serde_json::from_str(&s[pos..key_end]).ok()?;
        pos = skip_json_ws(bytes, key_end);
        if bytes.get(pos) != Some(&b':') {
            return None;
        }
        pos = skip_json_ws(bytes, pos + 1);
        let val_start = pos;
        let val_end = skip_json_value(bytes, val_start)?;
        map.insert(key, s[val_start..val_end].trim());
        pos = skip_json_ws(bytes, val_end);
        match *bytes.get(pos)? {
            b',' => pos = skip_json_ws(bytes, pos + 1),
            b'}' => return (skip_json_ws(bytes, pos + 1) == bytes.len()).then_some(map),
            _ => return None,
        }
    }
}

/// Scans top-level elements of a JSON array that has already been validated by
/// `serde_json`.
pub(crate) fn raw_json_array_elements(raw: &str) -> Option<Vec<&str>> {
    let s = raw.trim();
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'[') {
        return None;
    }
    let mut out = Vec::new();
    let mut pos = skip_json_ws(bytes, 1);
    if bytes.get(pos) == Some(&b']') {
        return (skip_json_ws(bytes, pos + 1) == bytes.len()).then_some(out);
    }
    loop {
        let val_start = pos;
        let val_end = skip_json_value(bytes, val_start)?;
        out.push(s[val_start..val_end].trim());
        pos = skip_json_ws(bytes, val_end);
        match *bytes.get(pos)? {
            b',' => pos = skip_json_ws(bytes, pos + 1),
            b']' => return (skip_json_ws(bytes, pos + 1) == bytes.len()).then_some(out),
            _ => return None,
        }
    }
}

struct ParsedBound {
    decimal: ExactDecimal,
    f64_val: f64,
}

fn parse_numeric_bound(
    tool_name: &str,
    path: &str,
    kw: &str,
    obj: &Map<String, Value>,
    raw_fields: Option<&HashMap<String, RawJson<'_>>>,
) -> Result<Option<ParsedBound>> {
    let Some(v) = obj.get(kw) else {
        return Ok(None);
    };
    let Some(f64_val) = v.as_f64().filter(|x| x.is_finite()) else {
        return Err(grammar_err(format!(
            "strict tool {tool_name:?} schema {path}/{kw} must be a finite number"
        )));
    };
    let raw_token_owned;
    let raw_token = match raw_fields {
        Some(fields) => fields
            .get(kw)
            .and_then(RawJson::as_number_token)
            .ok_or_else(|| {
                grammar_err(format!(
                    "strict tool {tool_name:?} schema {path}/{kw} must be a finite number"
                ))
            })?,
        None => {
            raw_token_owned = v.to_string();
            raw_token_owned.as_str()
        }
    };
    let decimal = ExactDecimal::parse(raw_token).ok_or_else(|| {
        grammar_err(format!(
            "strict tool {tool_name:?} schema {path}/{kw} must be a finite number"
        ))
    })?;
    Ok(Some(ParsedBound { decimal, f64_val }))
}

fn effective_f64_min(min: Option<f64>, excl_min: Option<f64>) -> (Option<f64>, bool) {
    match (min, excl_min) {
        (Some(mn), Some(xmn)) => {
            if xmn >= mn {
                (Some(xmn), true)
            } else {
                (Some(mn), false)
            }
        }
        (Some(mn), None) => (Some(mn), false),
        (None, Some(xmn)) => (Some(xmn), true),
        (None, None) => (None, false),
    }
}

fn effective_f64_max(max: Option<f64>, excl_max: Option<f64>) -> (Option<f64>, bool) {
    match (max, excl_max) {
        (Some(mx), Some(xmx)) => {
            if xmx <= mx {
                (Some(xmx), true)
            } else {
                (Some(mx), false)
            }
        }
        (Some(mx), None) => (Some(mx), false),
        (None, Some(xmx)) => (Some(xmx), true),
        (None, None) => (None, false),
    }
}

fn validate_exact_numeric_bounds(
    tool_name: &str,
    path: &str,
    kinds: &[&str],
    obj: &Map<String, Value>,
    raw_fields: Option<&HashMap<String, RawJson<'_>>>,
) -> Result<()> {
    let min = parse_numeric_bound(tool_name, path, "minimum", obj, raw_fields)?;
    let max = parse_numeric_bound(tool_name, path, "maximum", obj, raw_fields)?;
    let excl_min = parse_numeric_bound(tool_name, path, "exclusiveMinimum", obj, raw_fields)?;
    let excl_max = parse_numeric_bound(tool_name, path, "exclusiveMaximum", obj, raw_fields)?;

    if min.is_none() && max.is_none() && excl_min.is_none() && excl_max.is_none() {
        return Ok(());
    }

    let (llg_min_f, llg_min_excl) = effective_f64_min(
        min.as_ref().map(|b| b.f64_val),
        excl_min.as_ref().map(|b| b.f64_val),
    );
    let (llg_max_f, llg_max_excl) = effective_f64_max(
        max.as_ref().map(|b| b.f64_val),
        excl_max.as_ref().map(|b| b.f64_val),
    );

    if kinds.contains(&"integer") {
        let min_incl = match &min {
            Some(b) => Some(b.decimal.ceil_i128().ok_or_else(|| {
                grammar_err(format!(
                    "strict tool {tool_name:?} schema {path}/minimum cannot be represented exactly as an integer range bound"
                ))
            })?),
            None => None,
        };
        let min_excl = match &excl_min {
            Some(b) => Some(
                b.decimal
                    .floor_i128()
                    .and_then(|v| v.checked_add(1))
                    .ok_or_else(|| {
                        grammar_err(format!(
                            "strict tool {tool_name:?} schema {path}/exclusiveMinimum cannot be represented exactly as an integer range bound"
                        ))
                    })?,
            ),
            None => None,
        };
        let exact_min = match (min_incl, min_excl) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };

        let max_incl = match &max {
            Some(b) => Some(b.decimal.floor_i128().ok_or_else(|| {
                grammar_err(format!(
                    "strict tool {tool_name:?} schema {path}/maximum cannot be represented exactly as an integer range bound"
                ))
            })?),
            None => None,
        };
        let max_excl = match &excl_max {
            Some(b) => Some(
                b.decimal
                    .ceil_i128()
                    .and_then(|v| v.checked_sub(1))
                    .ok_or_else(|| {
                        grammar_err(format!(
                            "strict tool {tool_name:?} schema {path}/exclusiveMaximum cannot be represented exactly as an integer range bound"
                        ))
                    })?,
            ),
            None => None,
        };
        let exact_max = match (max_incl, max_excl) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };

        // Mirror llguidance's binary64 integer bound normalization and reject
        // whenever binary64 conversion, exclusive adjustment, or i64::MIN
        // would alter the enforced integer interval.
        let llg_int_min = llg_min_f.map(|v| {
            let adj = if llg_min_excl {
                if v.fract() != 0.0 { v.ceil() } else { v + 1.0 }
            } else {
                v.ceil()
            };
            adj as i64
        });
        let llg_int_max = llg_max_f.map(|v| {
            let adj = if llg_max_excl {
                if v.fract() != 0.0 { v.floor() } else { v - 1.0 }
            } else {
                v.floor()
            };
            adj as i64
        });

        let exact_int_empty = matches!((exact_min, exact_max), (Some(lo), Some(hi)) if lo > hi);
        let llg_int_empty = matches!((llg_int_min, llg_int_max), (Some(lo), Some(hi)) if lo > hi)
            || matches!(
                (llg_min_f, llg_max_f),
                (Some(mn), Some(mx)) if mn > mx || (mn == mx && (llg_min_excl || llg_max_excl))
            );
        if exact_int_empty != llg_int_empty {
            return Err(grammar_err(format!(
                "strict tool {tool_name:?} schema {path} integer range cannot be enforced at its exact decimal value"
            )));
        }
        // When both exact arithmetic and llguidance agree the integer branch is
        // empty, let llguidance decide satisfiability for the enclosing schema
        // (rejecting standalone integer schemas while keeping satisfiable
        // type-array or anyOf alternatives).
        if !exact_int_empty {
            if let Some(exact_lo) = exact_min
                && !llg_int_min.is_some_and(|lo| lo != i64::MIN && i128::from(lo) == exact_lo)
            {
                return Err(grammar_err(format!(
                    "strict tool {tool_name:?} schema {path} integer lower bound cannot be enforced at its exact decimal value"
                )));
            }
            if let Some(exact_hi) = exact_max
                && !llg_int_max.is_some_and(|hi| hi != i64::MIN && i128::from(hi) == exact_hi)
            {
                return Err(grammar_err(format!(
                    "strict tool {tool_name:?} schema {path} integer upper bound cannot be enforced at its exact decimal value"
                )));
            }
        }
    }

    if kinds.contains(&"number") {
        for (kw, bound) in [
            ("minimum", &min),
            ("maximum", &max),
            ("exclusiveMinimum", &excl_min),
            ("exclusiveMaximum", &excl_max),
        ] {
            if let Some(b) = bound {
                let formatted = format!("{}", b.f64_val);
                if ExactDecimal::parse(&formatted).as_ref() != Some(&b.decimal) {
                    return Err(grammar_err(format!(
                        "strict tool {tool_name:?} schema {path}/{kw} cannot be enforced at its exact decimal value"
                    )));
                }
            }
        }

        if let (Some(lo), Some(hi)) = (llg_min_f, llg_max_f) {
            let num_empty = lo > hi || (lo == hi && (llg_min_excl || llg_max_excl));
            if !num_empty {
                // llguidance's rx_float_range emits `(-0)` for a singleton `-0.0`
                // bound (rejecting `0`) and makes the fractional suffix optional
                // when both endpoints share an integer part and the lower-magnitude
                // bound is an exclusive integer (over-admitting the excluded integer
                // endpoint or `-0`).
                let neg_zero_singleton = lo == hi && lo == 0.0 && lo.is_sign_negative();
                let same_pos_int_excl_lo = lo < hi
                    && lo >= 0.0
                    && llg_min_excl
                    && lo.fract() == 0.0
                    && lo.trunc() == hi.trunc();
                let same_neg_int_excl_hi = lo < hi
                    && hi < 0.0
                    && llg_max_excl
                    && hi.fract() == 0.0
                    && (-lo).trunc() == (-hi).trunc();
                let straddles_neg_unit_excl_zero =
                    lo < 0.0 && hi == 0.0 && llg_max_excl && (-lo).trunc() == 0.0;
                if neg_zero_singleton
                    || same_pos_int_excl_lo
                    || same_neg_int_excl_hi
                    || straddles_neg_unit_excl_zero
                {
                    return Err(grammar_err(format!(
                        "strict tool {tool_name:?} schema {path} numeric range cannot be enforced at its exact decimal boundary"
                    )));
                }
            }
        }
    }

    Ok(())
}
fn opt_u64(
    tool_name: &str,
    obj: &Map<String, Value>,
    key: &str,
    path: &str,
) -> Result<Option<u64>> {
    match obj.get(key) {
        None => Ok(None),
        Some(v) => v.as_u64().map(Some).ok_or_else(|| {
            grammar_err(format!(
                "strict tool {tool_name:?} schema {path}/{key} must be a non-negative integer"
            ))
        }),
    }
}

fn declared_types<'a>(
    tool_name: &str,
    obj: &'a Map<String, Value>,
    path: &str,
) -> Result<Vec<&'a str>> {
    let Some(t) = obj.get("type") else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    match t {
        Value::String(s) => out.push(s.as_str()),
        Value::Array(arr) if !arr.is_empty() => {
            for item in arr {
                let s = item.as_str().ok_or_else(|| {
                    grammar_err(format!(
                        "strict tool {tool_name:?} schema {path}/type entries must be strings"
                    ))
                })?;
                if out.contains(&s) {
                    return Err(grammar_err(format!(
                        "strict tool {tool_name:?} schema {path}/type contains duplicate {s:?}"
                    )));
                }
                out.push(s);
            }
        }
        _ => {
            return Err(grammar_err(format!(
                "strict tool {tool_name:?} schema {path}/type must be a string or nonempty array"
            )));
        }
    }
    for &k in &out {
        if !matches!(
            k,
            "object" | "array" | "string" | "integer" | "number" | "boolean" | "null"
        ) {
            return Err(grammar_err(format!(
                "strict tool {tool_name:?} schema {path}/type has unknown JSON type {k:?}"
            )));
        }
    }
    Ok(out)
}

fn check_unguarded_ref_cycles(tool_name: &str, root: &Value) -> Result<()> {
    fn walk(
        tool_name: &str,
        root: &Value,
        node: &Map<String, Value>,
        id: &str,
        gray: &mut HashSet<String>,
        black: &mut HashSet<String>,
        nodes: &mut usize,
    ) -> Result<()> {
        if black.contains(id) {
            return Ok(());
        }
        *nodes += 1;
        if *nodes > MAX_SCHEMA_NODES {
            return Err(grammar_err(format!(
                "strict tool {tool_name:?} schema exceeds depth or node limits at {id}"
            )));
        }
        if !gray.insert(id.to_owned()) {
            return Err(grammar_err(format!(
                "strict tool {tool_name:?} schema contains cyclic unguarded $ref {id:?} at {id}"
            )));
        }
        if let Some(target) = node.get("$ref").and_then(Value::as_str)
            && let Some(next) = resolve_ref_value(root, target).and_then(Value::as_object)
        {
            walk(tool_name, root, next, target, gray, black, nodes)?;
        } else if let Some(branches) = node.get("anyOf").and_then(Value::as_array) {
            for (i, branch) in branches.iter().enumerate() {
                if let Some(next) = branch.as_object() {
                    walk(
                        tool_name,
                        root,
                        next,
                        &format!("{id}/anyOf/{i}"),
                        gray,
                        black,
                        nodes,
                    )?;
                }
            }
        }
        gray.remove(id);
        black.insert(id.to_owned());
        Ok(())
    }

    let mut gray = HashSet::new();
    let mut black = HashSet::new();
    let mut nodes = 0;
    let root_obj = root.as_object().ok_or_else(|| {
        grammar_err(format!(
            "strict tool {tool_name:?} schema must be a JSON object"
        ))
    })?;
    walk(
        tool_name, root, root_obj, "#", &mut gray, &mut black, &mut nodes,
    )?;
    for defs_key in ["$defs", "definitions"] {
        let Some(defs) = root.get(defs_key).and_then(Value::as_object) else {
            continue;
        };
        for (name, def_schema) in defs {
            let Some(def_obj) = def_schema.as_object() else {
                continue;
            };
            let escaped = name.replace('~', "~0").replace('/', "~1");
            walk(
                tool_name,
                root,
                def_obj,
                &format!("#/{defs_key}/{escaped}"),
                &mut gray,
                &mut black,
                &mut nodes,
            )?;
        }
    }
    Ok(())
}

enum LocalRef {
    Root,
    Def(&'static str, String),
}

fn parse_local_ref(target: &str) -> Option<LocalRef> {
    if target == "#" {
        return Some(LocalRef::Root);
    }
    let pointer = target.strip_prefix('#')?;
    let (defs_key, escaped) = pointer
        .strip_prefix("/$defs/")
        .map(|name| ("$defs", name))
        .or_else(|| {
            pointer
                .strip_prefix("/definitions/")
                .map(|name| ("definitions", name))
        })?;
    if escaped.contains('/')
        || escaped
            .split('~')
            .skip(1)
            .any(|part| !part.starts_with(['0', '1']))
    {
        return None;
    }
    Some(LocalRef::Def(
        defs_key,
        escaped.replace("~1", "/").replace("~0", "~"),
    ))
}

fn resolve_ref_value<'a>(root_val: &'a Value, target: &str) -> Option<&'a Value> {
    match parse_local_ref(target)? {
        LocalRef::Root => Some(root_val),
        LocalRef::Def(defs_key, name) => root_val.get(defs_key)?.as_object()?.get(&name),
    }
}

fn resolve_raw_ref<'a>(raw_root: &'a RawJson<'a>, target: &str) -> Option<&'a RawJson<'a>> {
    match parse_local_ref(target)? {
        LocalRef::Root => Some(raw_root),
        LocalRef::Def(defs_key, name) => {
            raw_root.as_object()?.get(defs_key)?.as_object()?.get(&name)
        }
    }
}

const INLINE_FLAGS: [u8; 7] = *b"imsRUux";
const FLAG_M: usize = 1;
const FLAG_U: usize = 5;

#[derive(Clone, Copy)]
struct InlineFlags([bool; 7]);

impl Default for InlineFlags {
    fn default() -> Self {
        let mut f = [false; 7];
        f[FLAG_U] = true;
        Self(f)
    }
}

impl InlineFlags {
    fn apply(&mut self, directive: &str) {
        let mut negated = false;
        for b in directive.bytes() {
            if b == b'-' {
                negated = true;
            } else if let Some(idx) = INLINE_FLAGS.iter().position(|&f| f == b) {
                self.0[idx] = !negated;
            }
        }
    }

    fn write_directive(self, out: &mut String) {
        let any_on = self.0.iter().enumerate().any(|(i, &on)| i != FLAG_U && on);
        if !any_on && self.0[FLAG_U] {
            return;
        }
        out.push_str("(?");
        for (i, &on) in self.0.iter().enumerate() {
            if i != FLAG_U && on {
                out.push(INLINE_FLAGS[i] as char);
            }
        }
        if !self.0[FLAG_U] {
            out.push_str("-u");
        }
        out.push(')');
    }
}

fn standalone_inline_flags_len(pat: &str) -> Option<usize> {
    let after_open = pat.strip_prefix("(?")?;
    let end = after_open.find(')')?;
    let flags = &after_open[..end];
    if flags.is_empty() {
        return None;
    }
    let mut seen = 0u8;
    let mut seen_neg = false;
    let mut after_neg = false;
    for b in flags.bytes() {
        if b == b'-' {
            if seen_neg {
                return None;
            }
            seen_neg = true;
        } else {
            let idx = INLINE_FLAGS.iter().position(|&f| f == b)?;
            let bit = 1u8 << idx;
            if seen & bit != 0 {
                return None;
            }
            seen |= bit;
            if seen_neg {
                after_neg = true;
            }
        }
    }
    if seen_neg && !after_neg {
        return None;
    }
    Some(2 + end + 1)
}

fn hex_escape_len(pat: &str) -> Option<usize> {
    let bytes = pat.as_bytes();
    if bytes.first() != Some(&b'\\') {
        return None;
    }
    let digits = match bytes.get(1) {
        Some(b'x') => 2,
        Some(b'u') => 4,
        Some(b'U') => 8,
        _ => return None,
    };
    if bytes.get(2) == Some(&b'{') {
        let mut end = 3;
        while bytes.get(end).is_some_and(u8::is_ascii_hexdigit) {
            end += 1;
        }
        (end > 3 && bytes.get(end) == Some(&b'}')).then_some(end + 1)
    } else {
        let end = 2 + digits;
        bytes
            .get(2..end)
            .is_some_and(|s| s.iter().all(u8::is_ascii_hexdigit))
            .then_some(end)
    }
}

fn named_capture_header_len(pat: &str) -> Option<usize> {
    let prefix_len = if pat.starts_with("(?P<") {
        4
    } else if pat.starts_with("(?<") {
        3
    } else {
        return None;
    };
    let mut chars = pat[prefix_len..].char_indices();
    let (_, first) = chars.next()?;
    if !(first == '_' || first.is_alphabetic()) {
        return None;
    }
    for (idx, ch) in chars {
        if ch == '>' {
            return Some(prefix_len + idx + 1);
        }
        if !(ch == '_' || ch == '.' || ch == '[' || ch == ']' || ch.is_alphanumeric()) {
            return None;
        }
    }
    None
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum ClassState {
    Open,
    AfterCaret,
    LeadingDash,
    Ready,
    Atom,
    RangeDash,
}

#[derive(Clone, Copy)]
enum Tail {
    None,
    Flags(usize),
    Anchor(usize),
}

impl Tail {
    fn start_flags(&mut self, pos: usize) {
        if matches!(self, Self::None) {
            *self = Self::Flags(pos);
        }
    }

    fn mark_anchor(&mut self, pos: usize) {
        *self = match *self {
            Self::None => Self::Anchor(pos),
            Self::Flags(cut) | Self::Anchor(cut) => Self::Anchor(cut),
        };
    }
}

fn unanchored_regex(pat: &str) -> String {
    let decimal = schema::decimal_pattern(pat);
    let pat = decimal.as_deref().unwrap_or(pat);
    // The lexer matches complete strings. Extend each top-level alternative
    // separately while carrying depth-0 inline flags across `|`.
    let mut out = String::with_capacity(pat.len() + 24);
    out.push_str("(?:");
    let header_len = out.len();
    let mut flags = InlineFlags::default();
    let mut start_flags = flags;
    let (mut body_start, mut left, mut at_branch_start) = (0usize, false, true);
    let (mut depth, mut escape) = (0usize, false);
    // Per-frame class state tracks leading `^`/`-`/`]`, range `-` endpoints
    // (`[A-[]`, `[\--[]`, `[A-\x5a-[a]]`), and nested set operators
    // (`--`, `&&`, `~~`).
    let mut class_stack: Vec<ClassState> = Vec::new();
    let mut tail = Tail::None;

    let mut flush =
        |end: usize, body_start: usize, start_flags: InlineFlags, left: bool, tail: Tail| {
            if out.len() > header_len {
                out.push('|');
            }
            let (body_end, right) = match tail {
                Tail::Anchor(cut) => (cut, true),
                Tail::None | Tail::Flags(_) => (end, false),
            };
            if !left {
                out.push_str("(?su:.*)");
            }
            out.push_str("(?:");
            start_flags.write_directive(&mut out);
            out.push_str(&pat[body_start..body_end]);
            out.push(')');
            if !right {
                out.push_str("(?su:.*)");
            }
        };

    let mut i = 0usize;
    while i < pat.len() {
        let c = pat[i..].chars().next().unwrap();
        if escape {
            escape = false;
            i += c.len_utf8();
            continue;
        }
        if let Some(state) = class_stack.last_mut() {
            if *state == ClassState::RangeDash {
                if c == ']' {
                    class_stack.pop();
                } else {
                    *state = ClassState::Ready;
                    if c == '\\' {
                        if let Some(len) = hex_escape_len(&pat[i..]) {
                            i += len;
                            continue;
                        }
                        escape = true;
                    }
                }
                i += c.len_utf8();
                continue;
            }
            match (*state, c) {
                (ClassState::Open, '^') => *state = ClassState::AfterCaret,
                (ClassState::Open | ClassState::AfterCaret | ClassState::LeadingDash, '-') => {
                    *state = ClassState::LeadingDash;
                }
                (ClassState::Open | ClassState::AfterCaret, ']') => *state = ClassState::Ready,
                (_, ']') => {
                    class_stack.pop();
                }
                (_, '[') => {
                    *state = ClassState::Ready;
                    class_stack.push(ClassState::Open);
                }
                (_, '\\') => {
                    *state = ClassState::Atom;
                    if let Some(len) = hex_escape_len(&pat[i..]) {
                        i += len;
                        continue;
                    }
                    escape = true;
                }
                (_, '&' | '-' | '~') if pat.as_bytes().get(i + 1) == Some(&(c as u8)) => {
                    *state = ClassState::Ready;
                    i += 2;
                    continue;
                }
                (ClassState::Atom, '-') => *state = ClassState::RangeDash,
                (_, '-') => *state = ClassState::Ready,
                _ => *state = ClassState::Atom,
            }
            i += c.len_utf8();
            continue;
        }
        if depth == 0 {
            if c == '|' {
                flush(i, body_start, start_flags, left, tail);
                i += 1;
                body_start = i;
                start_flags = flags;
                left = false;
                at_branch_start = true;
                tail = Tail::None;
                continue;
            }
            if c == '('
                && let Some(len) = standalone_inline_flags_len(&pat[i..])
            {
                flags.apply(&pat[i..i + len]);
                if at_branch_start {
                    start_flags = flags;
                    body_start = i + len;
                } else {
                    tail.start_flags(i);
                }
                i += len;
                continue;
            }
            if at_branch_start {
                if c == '^' && !flags.0[FLAG_M] {
                    left = true;
                    i += 1;
                    body_start = i;
                    continue;
                }
                if pat[i..].starts_with(r"\A") {
                    left = true;
                    i += 2;
                    body_start = i;
                    continue;
                }
                at_branch_start = false;
            }
            if pat[i..].starts_with(r"\z") {
                tail.mark_anchor(i);
                i += 2;
                continue;
            }
            if c == '$' && !flags.0[FLAG_M] {
                tail.mark_anchor(i);
                i += 1;
                continue;
            }
        }
        tail = Tail::None;
        match c {
            '\\' => escape = true,
            '[' => class_stack.push(ClassState::Open),
            '(' => {
                depth += 1;
                if let Some(len) = named_capture_header_len(&pat[i..]) {
                    i += len;
                    continue;
                }
            }
            ')' => depth = depth.saturating_sub(1),
            _ => {}
        }
        i += c.len_utf8();
    }
    flush(pat.len(), body_start, start_flags, left, tail);
    out.push(')');
    out
}

fn anchored_full_string_regex(pat: &str) -> String {
    // Wrap full-string custom tool regexes with \A...\z for JSON Schema
    // SearchRegex; derivre natively propagates start/end anchors across
    // top-level alternations and preserves inline flags inside (?:...).
    format!(r"\A(?:{pat})\z")
}

fn value_matches_kind(v: &Value, kind: &str) -> bool {
    match kind {
        "object" => v.is_object(),
        "array" => v.is_array(),
        "string" => v.is_string(),
        "integer" => v.as_number().is_some_and(|n| {
            n.is_i64()
                || n.is_u64()
                || n.as_f64()
                    .is_some_and(|x| x.is_finite() && x.fract() == 0.0)
        }),
        "number" => v.is_number(),
        "boolean" => v.is_boolean(),
        "null" => v.is_null(),
        _ => false,
    }
}

fn collect_rebased_defs(root_schema: &Value) -> Map<String, Value> {
    let mut root_obj = root_schema.as_object().unwrap().clone();
    let mut defs = Map::new();
    for key in ["$defs", "definitions"] {
        if let Some(d) = root_obj.remove(key).and_then(|v| v.as_object().cloned()) {
            for (k, v) in d {
                defs.insert(format!("{key}:{k}"), rewrite_refs(&v));
            }
        }
    }
    let clean_root = rewrite_refs(&Value::Object(root_obj));
    defs.insert("__strict_root__".into(), clean_root);
    defs
}

fn contains_reference(v: &Value) -> bool {
    match v {
        Value::Object(m) => m.contains_key("$ref") || m.values().any(contains_reference),
        Value::Array(a) => a.iter().any(contains_reference),
        _ => false,
    }
}

/// Attach rebased `$defs` (including `__strict_root__` for `$ref: "#"`) to an isolated
/// parameter JSON subschema so `TopLevelGrammar::from_json_schema` resolves all local `$ref`s.
fn embed_subschema_with_defs(root_schema: &Value, subschema: &Value) -> Value {
    if !contains_reference(subschema) {
        return subschema.clone();
    }
    let defs = collect_rebased_defs(root_schema);
    let mut out = rewrite_refs(subschema);
    if let Some(obj) = out.as_object_mut() {
        obj.remove("$defs");
        obj.remove("definitions");
        if !defs.is_empty() {
            obj.insert("$defs".into(), Value::Object(defs));
        }
    }
    out
}

/// Rebase `#` references onto `#/$defs/__strict_root__` so a strict schema can be
/// embedded inside TMLv0's `{"name": ..., "args": ...}` wrapper without breaking `$ref: "#"`.
fn embed_schema_in_tml_wrapper(tool_name: &str, schema: &Value) -> Value {
    let defs = collect_rebased_defs(schema);
    let clean_root = defs.get("__strict_root__").cloned().unwrap();
    let mut wrapper = serde_json::json!({
        "type": "object",
        "properties": {
            "name": { "const": tool_name },
            "args": clean_root,
        },
        "required": ["name", "args"],
        "additionalProperties": false,
    });
    if !defs.is_empty() {
        wrapper
            .as_object_mut()
            .unwrap()
            .insert("$defs".into(), Value::Object(defs));
    }
    wrapper
}

fn rewrite_refs(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut out = Map::new();
            for (k, v) in map {
                if k == "$ref"
                    && let Some(s) = v.as_str()
                {
                    let mapped = if s == "#" {
                        "#/$defs/__strict_root__".to_owned()
                    } else if let Some(rest) = s.strip_prefix("#/$defs/") {
                        format!("#/$defs/$defs:{rest}")
                    } else if let Some(rest) = s.strip_prefix("#/definitions/") {
                        format!("#/$defs/definitions:{rest}")
                    } else {
                        s.to_owned()
                    };
                    out.insert(k.clone(), Value::String(mapped));
                } else {
                    out.insert(k.clone(), rewrite_refs(v));
                }
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(rewrite_refs).collect()),
        other => other.clone(),
    }
}

#[derive(Clone)]
enum SplitBranches {
    Pure {
        string_branch: Option<Value>,
        nonstring_branch: Option<Value>,
    },
    UnsupportedMixed,
}

struct ExpansionBudget(usize);

impl std::io::Write for ExpansionBudget {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        self.0 = self
            .0
            .checked_sub(data.len())
            .ok_or_else(|| std::io::Error::other("strict schema expansion limit"))?;
        Ok(data.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl ExpansionBudget {
    fn charge(&mut self, bytes: usize) -> Result<()> {
        self.0 = self
            .0
            .checked_sub(bytes)
            .ok_or_else(|| grammar_err("strict schema expansion limit"))?;
        Ok(())
    }
    fn value(&mut self, v: &Value) -> Result<()> {
        serde_json::to_writer(self, v).map_err(|_| grammar_err("strict schema expansion limit"))
    }
    // Walk exactly the reference/anyOf edges the wire splitter unfolds. An
    // alias used twice costs twice; no intermediate schemas are materialized.
    fn split(&mut self, root: &Value, v: &Value, depth: usize) -> Result<()> {
        if depth > MAX_SCHEMA_DEPTH {
            return Err(grammar_err("strict schema expansion depth limit"));
        }
        self.charge(std::mem::size_of::<Value>())?;
        if let Some(reference) = v.get("$ref").and_then(Value::as_str) {
            return self.split(
                root,
                resolve_ref_value(root, reference)
                    .ok_or_else(|| grammar_err("unresolved strict property reference"))?,
                depth + 1,
            );
        }
        if let Some(branches) = v.get("anyOf").and_then(Value::as_array) {
            for branch in branches {
                self.split(root, branch, depth + 1)?;
            }
            return Ok(());
        }
        self.value(v)?;
        if v.get("type").is_some_and(Value::is_array) {
            self.value(v)?;
        }
        Ok(())
    }
}

fn wire_hints<'a>(
    presentation: Option<&'a mut crate::output::tagged::OutputConfig>,
    name: &str,
    has_fields: bool,
) -> Result<Option<&'a mut Map<String, Value>>> {
    let Some(output) = presentation.filter(|_| has_fields) else {
        return Ok(None);
    };
    output
        .tools
        .iter_mut()
        .find(|tool| tool["function"]["name"].as_str() == Some(name))
        .and_then(|tool| tool.pointer_mut("/function/parameters/properties"))
        .and_then(Value::as_object_mut)
        .map(Some)
        .ok_or_else(|| grammar_err("strict tool has no matching output descriptor"))
}

// The tag parser needs only the wire representation chosen by the grammar.
// Its private output descriptor is distinct from the prompt and final schema.
fn set_wire_hint(
    hints: &mut Option<&mut Map<String, Value>>,
    key: &str,
    schema: &Value,
    raw_string: bool,
) {
    if schema["type"].is_string() {
        return;
    }
    if let Some(property) = hints.as_deref_mut().and_then(|props| props.get_mut(key)) {
        *property = if raw_string {
            serde_json::json!({"type":"string"})
        } else {
            serde_json::json!({"type":["object","array","number","boolean","null"]})
        };
    }
}

fn split_top_property(root: &Value, prop_schema: &Value) -> SplitBranches {
    let mut resolved = prop_schema;
    let mut remaining = MAX_SCHEMA_DEPTH;
    while let Some(r) = resolved.get("$ref").and_then(Value::as_str) {
        if remaining == 0 {
            return SplitBranches::UnsupportedMixed;
        }
        remaining -= 1;
        let Some(v) = resolve_ref_value(root, r) else {
            return SplitBranches::UnsupportedMixed;
        };
        resolved = v;
    }
    let obj = resolved.as_object().unwrap();
    if let Some(any_of) = obj.get("anyOf").and_then(Value::as_array) {
        let mut s_alts = Vec::new();
        let mut ns_alts = Vec::new();
        for b in any_of {
            match split_top_property(root, b) {
                SplitBranches::Pure {
                    string_branch,
                    nonstring_branch,
                } => {
                    if let Some(sb) = string_branch {
                        s_alts.push(sb);
                    }
                    if let Some(nb) = nonstring_branch {
                        ns_alts.push(nb);
                    }
                }
                SplitBranches::UnsupportedMixed => return SplitBranches::UnsupportedMixed,
            }
        }
        let s_out = match s_alts.len() {
            0 => None,
            1 => Some(s_alts.remove(0)),
            _ => Some(serde_json::json!({"anyOf": s_alts})),
        };
        let ns_out = match ns_alts.len() {
            0 => None,
            1 => Some(ns_alts.remove(0)),
            _ => Some(serde_json::json!({"anyOf": ns_alts})),
        };
        return SplitBranches::Pure {
            string_branch: s_out,
            nonstring_branch: ns_out,
        };
    }
    if let Some(c) = obj.get("const") {
        return if c.is_string() {
            SplitBranches::Pure {
                string_branch: Some(resolved.clone()),
                nonstring_branch: None,
            }
        } else {
            SplitBranches::Pure {
                string_branch: None,
                nonstring_branch: Some(resolved.clone()),
            }
        };
    }
    if let Some(en) = obj.get("enum").and_then(Value::as_array) {
        let strs: Vec<_> = en.iter().filter(|v| v.is_string()).cloned().collect();
        let nonstrs: Vec<_> = en.iter().filter(|v| !v.is_string()).cloned().collect();
        return SplitBranches::Pure {
            string_branch: (!strs.is_empty()).then(|| serde_json::json!({"enum": strs})),
            nonstring_branch: (!nonstrs.is_empty()).then(|| serde_json::json!({"enum": nonstrs})),
        };
    }
    match obj.get("type") {
        Some(Value::String(s)) if s == "string" => SplitBranches::Pure {
            string_branch: Some(resolved.clone()),
            nonstring_branch: None,
        },
        Some(Value::String(_)) => SplitBranches::Pure {
            string_branch: None,
            nonstring_branch: Some(resolved.clone()),
        },
        Some(Value::Array(arr)) => {
            let has_str = arr.iter().any(|v| v.as_str() == Some("string"));
            let others: Vec<_> = arr
                .iter()
                .filter(|v| v.as_str() != Some("string"))
                .cloned()
                .collect();
            let s_branch = has_str.then(|| {
                let mut m = obj.clone();
                m.insert("type".into(), Value::String("string".into()));
                Value::Object(m)
            });
            let ns_branch = (!others.is_empty()).then(|| {
                let mut m = obj.clone();
                for k in ["minLength", "maxLength", "pattern"] {
                    m.remove(k);
                }
                m.insert(
                    "type".into(),
                    if others.len() == 1 {
                        others[0].clone()
                    } else {
                        Value::Array(others)
                    },
                );
                Value::Object(m)
            });
            SplitBranches::Pure {
                string_branch: s_branch,
                nonstring_branch: ns_branch,
            }
        }
        _ => SplitBranches::UnsupportedMixed,
    }
}

/// Build an isolated subgrammar matching a raw string parameter body AND consuming its
/// closing wire delimiter via lazy `[suffix=...]` so `llguidance` needs zero token backtracking.
#[derive(Clone, Copy)]
pub(super) enum ParameterClose<'a> {
    Text(&'a str),
    Dsml(u32, &'a str),
    Token(u32),
}

pub(super) fn forbidden_text_expr(
    close_delimiter: ParameterClose<'_>,
    forbidden_substrings: &[&str],
) -> Option<String> {
    let mut forbid_parts = forbidden_substrings
        .iter()
        .map(|s| serde_json::to_string(s).unwrap())
        .collect::<Vec<_>>();
    if matches!(
        close_delimiter,
        ParameterClose::Text(close) if close.ends_with("</parameter>")
    ) {
        forbid_parts.extend([
            "/<\\s*\\/\\s*parameter\\s*>/".to_owned(),
            "/<\\s*parameter\\s*=/".to_owned(),
        ]);
    }
    (!forbid_parts.is_empty()).then(|| forbid_parts.join(" | "))
}

fn qwen_parameter_boundary(text: &str) -> bool {
    text.match_indices('<').any(|(at, _)| {
        let tail = text[at + 1..].trim_start();
        if let Some(tail) = tail.strip_prefix('/') {
            return tail
                .trim_start()
                .strip_prefix("parameter")
                .is_some_and(|tail| tail.trim_start().starts_with('>'));
        }
        tail.strip_prefix("parameter")
            .is_some_and(|tail| tail.trim_start().starts_with('='))
    })
}

fn raw_string_has_forbidden_boundary(
    text: &str,
    close_delimiter: ParameterClose<'_>,
    forbidden_substrings: &[&str],
) -> bool {
    forbidden_substrings.iter().any(|bad| text.contains(bad))
        || matches!(
            close_delimiter,
            ParameterClose::Text(close)
                if close.ends_with("</parameter>") && qwen_parameter_boundary(text)
        )
}

fn build_raw_string_with_close_subgrammar(
    tool_name: &str,
    sub_name: String,
    s_schema: &Value,
    close_delimiter: ParameterClose<'_>,
    forbidden_substrings: &[&str],
) -> Result<GrammarWithLexer> {
    let mut rules = String::new();
    let mut counter = 0usize;
    let start_expr = lower_raw_string_with_close_expr(
        tool_name,
        s_schema,
        close_delimiter,
        forbidden_substrings,
        &mut rules,
        &mut counter,
    )?;
    rules.push_str(&format!("start: {start_expr}\n"));
    let mut g = GrammarWithLexer::from_lark(rules);
    g.name = Some(sub_name);
    Ok(g)
}

fn build_custom_regex_with_close_subgrammar(
    sub_name: String,
    source: &str,
    close_delimiter: ParameterClose<'_>,
    forbidden_substrings: &[&str],
) -> Result<GrammarWithLexer> {
    let rx = llguidance::regex_to_lark(source, "");
    let forbid_expr = forbidden_text_expr(close_delimiter, forbidden_substrings);
    let body = match &forbid_expr {
        Some(forbid_expr) => {
            format!("(/(?s:.*)/ & ~(/(?s:.*)/ ({forbid_expr}) /(?s:.*)/)) & /{rx}/")
        }
        None => format!("/{rx}/"),
    };
    let rules = match close_delimiter {
        ParameterClose::Text(close) => {
            let close_lit = serde_json::to_string(close).unwrap();
            format!("RAW_BODY: {body}\nstart[suffix={close_lit}]: RAW_BODY\n")
        }
        ParameterClose::Dsml(id, tail) => {
            let tail_lit = serde_json::to_string(tail).unwrap();
            format!(
                "RAW_BODY: ({body}) \"</\"\nstart: RAW_BODY <[{id}]> {tail_lit}\n"
            )
        }
        ParameterClose::Token(id) => {
            let can_be_empty = super::lark_close::regex_can_be_empty(&rx, "")?;
            if can_be_empty {
                format!("RAW_BODY: ({body}) & /(?s:.+)/\nstart: RAW_BODY? <[{id}]>\n")
            } else {
                format!("RAW_BODY: ({body}) & /(?s:.+)/\nstart: RAW_BODY <[{id}]>\n")
            }
        }
    };
    let mut g = GrammarWithLexer::from_lark(rules);
    g.name = Some(sub_name);
    Ok(g)
}

fn build_custom_lark_with_close_subgrammar(
    sub_name: String,
    source: &str,
    close_delimiter: ParameterClose<'_>,
    forbidden_substrings: &[&str],
) -> Result<GrammarWithLexer> {
    let rewritten =
        super::lark_close::rewrite_custom_lark_with_close(source, close_delimiter, forbidden_substrings)?;
    let mut g = GrammarWithLexer::from_lark(rewritten);
    g.name = Some(sub_name);
    Ok(g)
}

fn lower_raw_string_with_close_expr(
    tool_name: &str,
    s_schema: &Value,
    close_delimiter: ParameterClose<'_>,
    forbidden_substrings: &[&str],
    rules: &mut String,
    counter: &mut usize,
) -> Result<String> {
    let id = *counter;
    *counter += 1;
    let rname = format!("rstr_{id}");
    let close_lit = match close_delimiter {
        ParameterClose::Text(s) => serde_json::to_string(s).unwrap(),
        ParameterClose::Dsml(id, tag) => {
            format!("\"</\" <[{id}]> {}", serde_json::to_string(tag).unwrap())
        }
        ParameterClose::Token(id) => format!("<[{id}]>"),
    };
    let obj = s_schema.as_object().unwrap();

    if let Some(any_of) = obj.get("anyOf").and_then(Value::as_array) {
        let mut alts = Vec::new();
        for b in any_of {
            alts.push(lower_raw_string_with_close_expr(
                tool_name,
                b,
                close_delimiter,
                forbidden_substrings,
                rules,
                counter,
            )?);
        }
        rules.push_str(&format!("{rname}: {}\n", alts.join(" | ")));
        return Ok(rname);
    }
    if let Some(s) = obj.get("const").and_then(Value::as_str) {
        if raw_string_has_forbidden_boundary(s, close_delimiter, forbidden_substrings) {
            return Err(grammar_err(format!(
                "strict tool {tool_name:?} string const contains wire delimiter text"
            )));
        }
        rules.push_str(&format!(
            "{rname}: {} {close_lit}\n",
            serde_json::to_string(s).unwrap()
        ));
        return Ok(rname);
    }
    if let Some(en) = obj.get("enum").and_then(Value::as_array) {
        let mut alts = Vec::with_capacity(en.len());
        for v in en {
            let s = v.as_str().unwrap();
            if raw_string_has_forbidden_boundary(s, close_delimiter, forbidden_substrings) {
                return Err(grammar_err(format!(
                    "strict tool {tool_name:?} string enum contains wire delimiter text"
                )));
            }
            alts.push(serde_json::to_string(s).unwrap());
        }
        rules.push_str(&format!("{rname}: ({}) {close_lit}\n", alts.join(" | ")));
        return Ok(rname);
    }

    let min_len = obj.get("minLength").and_then(Value::as_u64);
    let max_len = obj.get("maxLength").and_then(Value::as_u64);
    let pat = obj.get("pattern").and_then(Value::as_str);

    let mut clauses = Vec::new();
    if matches!(
        close_delimiter,
        ParameterClose::Text(_) | ParameterClose::Token(_)
    ) {
        if let Some(forbid_expr) = forbidden_text_expr(close_delimiter, forbidden_substrings) {
            clauses.push(format!(
                "(/(?s:.*)/ & ~(/(?s:.*)/ ({forbid_expr}) /(?s:.*)/))"
            ));
        }
    }
    if min_len.is_some() || max_len.is_some() {
        let lo = min_len.unwrap_or(0);
        let q = match max_len {
            Some(hi) => format!("{{{lo},{hi}}}"),
            None => format!("{{{lo},}}"),
        };
        clauses.push(format!("/(?s:.){q}/"));
    }
    let mut pat_lark = None;
    if let Some(p) = pat {
        let unanch = llguidance::regex_to_lark(&unanchored_regex(p), "");
        clauses.push(format!("/{unanch}/"));
        pat_lark = Some(unanch);
    }

    let term = format!("RAW_BODY_{id}");
    // A DSML close contains the dedicated DSML token, which text lexemes cannot
    // consume. Avoid intersecting every raw value with a redundant decoded-marker
    // exclusion; on a checkpoint vocabulary that product can exhaust the lexer
    // expression bound while computing a generation mask.
    let body = if clauses.is_empty() {
        "/(?s:.*)/".to_owned()
    } else {
        clauses.join(" & ")
    };
    match close_delimiter {
        ParameterClose::Text(_) => rules.push_str(&format!(
            "{term}: ({body})\n{rname}[suffix={close_lit}]: {term}\n"
        )),
        ParameterClose::Dsml(id, tag) => rules.push_str(&format!(
            "{term}: ({body}) \"</\"\n{rname}: {term} <[{id}]> {}\n",
            serde_json::to_string(tag).unwrap()
        )),
        ParameterClose::Token(id) => {
            let can_be_empty = min_len.unwrap_or(0) == 0
                && match pat_lark.as_deref() {
                    Some(rx) => super::lark_close::regex_can_be_empty(rx, "")?,
                    None => true,
                };
            if can_be_empty {
                rules.push_str(&format!(
                    "{term}: ({body}) & /(?s:.+)/\n{rname}: {term}? <[{id}]>\n"
                ));
            } else {
                rules.push_str(&format!(
                    "{term}: ({body}) & /(?s:.+)/\n{rname}: {term} <[{id}]>\n"
                ));
            }
        }
    }
    Ok(rname)
}

fn xml_string_literal_expr(s: &str, param_close_id: Option<u32>) -> String {
    let plain_close = match param_close_id {
        Some(id) => format!("<[{id}]>"),
        None => serde_json::to_string("</param>").unwrap(),
    };
    let cdata_close = match param_close_id {
        Some(id) => format!("\"]]>\" <[{id}]>"),
        None => serde_json::to_string("]]></param>").unwrap(),
    };
    let s_lit = serde_json::to_string(s).unwrap();
    let plain_ok = !s.contains('<') && !s.contains('&');
    let cdata_ok = !s.contains("]]>");
    match (plain_ok, cdata_ok) {
        (true, true) => format!("({s_lit} {plain_close} | \"<![CDATA[\" {s_lit} {cdata_close})"),
        (false, true) => format!("\"<![CDATA[\" {s_lit} {cdata_close}"),
        (true, false) => format!("{s_lit} {plain_close}"),
        (false, false) => {
            let escaped = s.replace('&', "&amp;").replace('<', "&lt;");
            format!("{} {plain_close}", serde_json::to_string(&escaped).unwrap())
        }
    }
}

fn lower_xml_string_param_expr(
    tool_name: &str,
    s_schema: &Value,
    param_close_id: Option<u32>,
    rules: &mut String,
    counter: &mut usize,
) -> Result<String> {
    let obj = s_schema.as_object().unwrap();
    if let Some(any_of) = obj.get("anyOf").and_then(Value::as_array) {
        let mut alts = Vec::with_capacity(any_of.len());
        for b in any_of {
            alts.push(lower_xml_string_param_expr(
                tool_name,
                b,
                param_close_id,
                rules,
                counter,
            )?);
        }
        let id = *counter;
        *counter += 1;
        let rname = format!("xstr_{id}");
        rules.push_str(&format!("{rname}: {}\n", alts.join(" | ")));
        return Ok(rname);
    }
    if let Some(s) = obj.get("const").and_then(Value::as_str) {
        let id = *counter;
        *counter += 1;
        let rname = format!("xstr_{id}");
        rules.push_str(&format!(
            "{rname}: {}\n",
            xml_string_literal_expr(s, param_close_id)
        ));
        return Ok(rname);
    }
    if let Some(en) = obj.get("enum").and_then(Value::as_array) {
        let id = *counter;
        *counter += 1;
        let rname = format!("xstr_{id}");
        let alts: Vec<String> = en
            .iter()
            .map(|v| xml_string_literal_expr(v.as_str().unwrap(), param_close_id))
            .collect();
        rules.push_str(&format!("{rname}: {}\n", alts.join(" | ")));
        return Ok(rname);
    }

    let plain_close = match param_close_id {
        Some(id) => ParameterClose::Token(id),
        None => ParameterClose::Text("</param>"),
    };
    let (cdata_close, cdata_tail) = match param_close_id {
        Some(id) => (ParameterClose::Text("]]>"), format!(" <[{id}]>")),
        None => (ParameterClose::Text("]]></param>"), String::new()),
    };
    let plain_r = lower_raw_string_with_close_expr(
        tool_name,
        s_schema,
        plain_close,
        &["<", "&"],
        rules,
        counter,
    )?;
    let cdata_r = lower_raw_string_with_close_expr(
        tool_name,
        s_schema,
        cdata_close,
        &["]]>"],
        rules,
        counter,
    )?;
    let id = *counter;
    *counter += 1;
    let rname = format!("xstr_{id}");
    rules.push_str(&format!(
        "{rname}: {plain_r} | \"<![CDATA[\" {cdata_r}{cdata_tail}\n"
    ));
    Ok(rname)
}

fn build_xml_string_param_subgrammar(
    tool_name: &str,
    sub_name: String,
    s_schema: &Value,
    param_close_id: Option<u32>,
) -> Result<GrammarWithLexer> {
    let mut rules = String::new();
    let mut counter = 0usize;
    let start_expr = lower_xml_string_param_expr(
        tool_name,
        s_schema,
        param_close_id,
        &mut rules,
        &mut counter,
    )?;
    rules.push_str(&format!("start: {start_expr}\n"));
    let mut g = GrammarWithLexer::from_lark(rules);
    g.name = Some(sub_name);
    Ok(g)
}

fn push_json_param_subgrammar(
    subgrammars: &mut Vec<GrammarWithLexer>,
    sub_name: String,
    root_schema: &Value,
    param_schema: &Value,
) -> String {
    let embedded = embed_subschema_with_defs(root_schema, param_schema);
    let mut g = schema::grammar(embedded).grammars.remove(0);
    g.name = Some(sub_name.clone());
    subgrammars.push(g);
    format!("@{sub_name}")
}

fn push_plain_answer_subgrammar(
    compiler: &GrammarCompiler,
    subgrammars: &mut Vec<GrammarWithLexer>,
    forbidden_literals: &[&str],
    excluded_token_ids: &[u32],
) {
    let forbid = forbidden_literals
        .iter()
        .map(|s| serde_json::to_string(s).unwrap())
        .collect::<Vec<_>>()
        .join(" | ");
    let specials: Vec<_> = compiler
        .special_tokens
        .iter()
        .filter(|(id, spelling)| {
            !excluded_token_ids.contains(id)
                && !compiler.eos_ids.contains(id)
                && !forbidden_literals
                    .iter()
                    .any(|lit| spelling.contains(lit) || spelling.chars().any(|c| lit.contains(c)))
        })
        .map(|(id, _)| id.to_string())
        .collect();
    let mut lark = format!("PLAIN_SEG: (/(?s:.+)/ & ~(/(?s:.*)/ ({forbid}) /(?s:.*)/))\n");
    if specials.is_empty() {
        lark.push_str("start: PLAIN_SEG?\n");
    } else {
        lark.push_str(&format!(
            "start: PLAIN_SEG? (<[{}]> PLAIN_SEG?)*\n",
            specials.join(",")
        ));
    }
    let mut g = GrammarWithLexer::from_lark(lark);
    g.name = Some("plain_answer".into());
    subgrammars.push(g);
}

// The tagged parsers require a name followed by a parameter or closing tag.
// The opener alone can be ordinary text, including in quoted examples.
fn push_tagged_answer(subgrammars: &mut Vec<GrammarWithLexer>, call_prefix: &str) {
    let mut g = GrammarWithLexer::from_lark(format!(
        "PLAIN: (/(?s:.+)/ & ~(/(?s:.*)/ /{call_prefix}/ /(?s:.*)/))\nstart: PLAIN?\n"
    ));
    g.name = Some("plain_answer".into());
    subgrammars.push(g);
}

impl GrammarCompiler {
    #[cfg(test)]
    pub(crate) fn compile_with_strict_tools(
        &self,
        answer_constraint: Option<AnswerConstraint<'_>>,
        envelope: Option<&OutputEnvelope>,
        plan: &ToolGrammarPlan,
    ) -> Result<RequestGrammar> {
        for tool in &plan.tools {
            match tool.constraint {
                ToolConstraint::StrictSchema(schema) => {
                    validate_strict_tool_schema(self, &tool.name, schema)?;
                }
                ToolConstraint::CustomGrammar { syntax, source } => {
                    self.compile_text(syntax, source)?;
                }
                ToolConstraint::Free => {}
            }
        }
        self.compile_presented_strict_tools(answer_constraint, envelope, plan, None)
    }

    pub(crate) fn compile_presented_strict_tools(
        &self,
        answer_constraint: Option<AnswerConstraint<'_>>,
        envelope: Option<&OutputEnvelope>,
        plan: &ToolGrammarPlan,
        mut presentation: Option<&mut crate::output::tagged::OutputConfig>,
    ) -> Result<RequestGrammar> {
        let Some((kind, wrapping_newlines, ref sep)) = plan.syntax else {
            return Err(grammar_err(
                "strict function tool schemas require a prepared model tool parser",
            ));
        };
        let Some(envelope) = envelope else {
            return Err(grammar_err(
                "strict function tool schemas require a parsed output envelope",
            ));
        };
        // Request admission has already validated every strict schema and compiled
        // its completed-argument validator. This pass only budgets and composes the
        // parser-specific wire grammar.
        let mut budget = ExpansionBudget(MAX_GRAMMAR_BYTES);
        for tool in &plan.tools {
            match tool.constraint {
                ToolConstraint::StrictSchema(schema) => {
                    budget.value(schema)?;
                    if kind == ToolParserKind::TmlJson {
                        // The wrapper can only rename references, not unfold them.
                        let mut structural = ExpansionBudget(MAX_GRAMMAR_BYTES);
                        for field in [
                            "$defs",
                            "definitions",
                            "type",
                            "properties",
                            "required",
                            "items",
                            "prefixItems",
                            "anyOf",
                        ] {
                            if let Some(v) = schema.get(field) {
                                structural.split(schema, v, 0)?;
                            }
                        }
                    }
                }
                ToolConstraint::CustomGrammar { syntax, source } => {
                    let compiled = compiles_custom_tool_grammar(kind, syntax);
                    if compiled && !valid_wire_ident(&tool.name) {
                        return Err(grammar_err(format!(
                            "custom tool {:?} name contains characters unsupported by tool wire framing",
                            tool.name
                        )));
                    }
                    match syntax {
                        "lark" => validate_lark(source)?,
                        "regex" if !source.is_empty() && source.len() <= MAX_GRAMMAR_BYTES => {}
                        _ => {
                            return Err(grammar_err(
                                "custom tool format requires a bounded Lark or regex grammar",
                            ));
                        }
                    }
                    if compiled {
                        budget.charge(source.len())?;
                    }
                }
                ToolConstraint::Free => {}
            }
        }
        for tool in &plan.tools {
            let mark_strict = matches!(tool.constraint, ToolConstraint::StrictSchema(_))
                || matches!(
                    tool.constraint,
                    ToolConstraint::CustomGrammar { syntax, .. }
                        if compiles_custom_tool_grammar(kind, syntax)
                );
            if mark_strict && let Some(output) = presentation.as_deref_mut() {
                let function = output
                    .tools
                    .iter_mut()
                    .filter_map(|t| t.get_mut("function"))
                    .find(|f| f["name"].as_str() == Some(&tool.name))
                    .ok_or_else(|| grammar_err("missing strict output tool"))?;
                function["strict"] = Value::Bool(true);
            }
            let ToolConstraint::StrictSchema(schema) = tool.constraint else {
                continue;
            };
            let before = budget.0;
            budget.value(schema)?;
            let source_bytes = before - budget.0;
            if kind == ToolParserKind::TmlJson || kind == ToolParserKind::DelimitedArgsJson {
                budget.charge(source_bytes)?;
            } else if let Some(props) = schema.get("properties").and_then(Value::as_object) {
                for prop in props.values() {
                    if contains_reference(prop) {
                        budget.charge(source_bytes)?;
                    }
                    budget.split(schema, prop, 0)?;
                }
            }
        }
        match kind {
            ToolParserKind::TmlJson => {
                self.compile_strict_tml(answer_constraint, envelope, plan, &mut budget)
            }
            ToolParserKind::DelimitedArgsJson => {
                self.compile_strict_delimited_args(answer_constraint, envelope, plan, &mut budget)
            }
            ToolParserKind::Dsml => {
                self.compile_strict_dsml(answer_constraint, envelope, plan, sep == " ")
            }
            ToolParserKind::QwenCoder => self.compile_strict_qwen(
                answer_constraint,
                envelope,
                plan,
                wrapping_newlines > 0,
                presentation,
                &mut budget,
            ),
            ToolParserKind::GlmArgumentTags => {
                self.compile_strict_glm(answer_constraint, envelope, plan, presentation)
            }
            ToolParserKind::HyArgumentTags => {
                self.compile_strict_hy_argument_tags(answer_constraint, envelope, plan, presentation)
            }
            ToolParserKind::XmlFunctionElements => self.compile_strict_xml_function(
                answer_constraint,
                envelope,
                plan,
                presentation,
                &mut budget,
            ),
            ToolParserKind::Atem => self.compile_forced_atem(answer_constraint, envelope, plan),
            other => Err(grammar_err(format!(
                "strict function tool schemas are not supported for {other:?} tool syntax"
            ))),
        }
    }

    fn prepare_answer_subgrammar(
        &self,
        answer_constraint: Option<AnswerConstraint<'_>>,
        forbid_lark: bool,
        emit_subgrammar: bool,
        subgrammars: &mut Vec<GrammarWithLexer>,
    ) -> Result<bool> {
        match answer_constraint {
            None => Ok(false),
            Some(AnswerConstraint::Lark(_)) if forbid_lark => Err(grammar_err(
                "custom Lark response grammars cannot be combined with strict function tools on tag-delimited models",
            )),
            Some(AnswerConstraint::Lark(source)) => {
                if emit_subgrammar {
                    validate_lark(source)?;
                    let mut g = GrammarWithLexer::from_lark(source.to_owned());
                    g.name = Some("answer".into());
                    subgrammars.push(g);
                } else {
                    self.compile_lark(source)?;
                }
                Ok(true)
            }
            Some(AnswerConstraint::JsonObject) => {
                if emit_subgrammar {
                    let mut g =
                        TopLevelGrammar::from_json_schema(serde_json::json!({"type": "object"}))
                            .grammars
                            .remove(0);
                    g.name = Some("answer".into());
                    subgrammars.push(g);
                }
                Ok(true)
            }
            Some(AnswerConstraint::Json(schema)) => {
                if emit_subgrammar {
                    if schema.to_string().len() > MAX_GRAMMAR_BYTES {
                        return Err(grammar_err(format!(
                            "JSON schema exceeds {MAX_GRAMMAR_BYTES} bytes"
                        )));
                    }
                    let mut nodes = 0;
                    validate_schema_nodes(schema, "$", 0, &mut nodes)?;
                    let mut g = schema::grammar(schema.clone()).grammars.remove(0);
                    g.name = Some("answer".into());
                    subgrammars.push(g);
                } else {
                    self.compile_json_schema(schema)?;
                }
                Ok(true)
            }
        }
    }

    fn compile_strict_tml(
        &self,
        answer_constraint: Option<AnswerConstraint<'_>>,
        envelope: &OutputEnvelope,
        plan: &ToolGrammarPlan,
        budget: &mut ExpansionBudget,
    ) -> Result<RequestGrammar> {
        use crate::output::tagged::OutputStart;
        let recipient = envelope
            .recipient
            .as_ref()
            .ok_or_else(|| grammar_err("missing TMLv0 recipient envelope"))?;
        let restart = self.marker("<|message_model|>");
        let end = self.marker("<|end_message|>");
        let mut rules = self.region("thinking_body", "<|end_message|>");
        let mut subgrammars = Vec::new();
        let has_structured_answer =
            self.prepare_answer_subgrammar(answer_constraint, false, true, &mut subgrammars)?;
        if has_structured_answer {
            rules.push_str(&format!(
                "thinking: {} thinking_body {restart}\nanswer: {} @answer {end}\n",
                self.marker("<|content_thinking|>"),
                self.marker("<|content_text|>")
            ));
        } else {
            rules.push_str(&self.region("plain_text_body", "<|end_message|>"));
            rules.push_str(&format!(
                "thinking: {} thinking_body {restart}\nanswer: {} plain_text_body\n",
                self.marker("<|content_thinking|>"),
                self.marker("<|content_text|>")
            ));
        }
        let mut tool_rules = Vec::new();
        for (index, tool) in plan.tools.iter().enumerate() {
            let wrapper = match tool.constraint {
                ToolConstraint::StrictSchema(schema) => {
                    embed_schema_in_tml_wrapper(&tool.name, schema)
                }
                ToolConstraint::CustomGrammar {
                    syntax: "regex",
                    source,
                } => serde_json::json!({
                    "type": "object",
                    "properties": {
                        "name": { "const": tool.name },
                        "args": {
                            "type": "object",
                            "properties": {
                                "input": {
                                    "type": "string",
                                    "pattern": anchored_full_string_regex(source),
                                }
                            },
                            "required": ["input"],
                            "additionalProperties": false,
                        }
                    },
                    "required": ["name", "args"],
                    "additionalProperties": false,
                }),
                ToolConstraint::CustomGrammar { .. } => serde_json::json!({
                    "type": "object",
                    "properties": {
                        "name": { "const": tool.name },
                        "args": {
                            "type": "object",
                            "properties": {
                                "input": { "type": "string" }
                            },
                            "required": ["input"],
                            "additionalProperties": false,
                        }
                    },
                    "required": ["name", "args"],
                    "additionalProperties": false,
                }),
                ToolConstraint::Free => serde_json::json!({
                    "type": "object",
                    "properties": {
                        "name": { "const": tool.name },
                        "args": { "type": "object" }
                    },
                    "required": ["name", "args"],
                    "additionalProperties": false,
                }),
            };
            budget.value(&wrapper)?;
            let mut payload = schema::grammar(wrapper).grammars.remove(0);
            payload.name = Some(format!("payload_{index}"));
            subgrammars.push(payload);
            rules.push_str(&format!(
                "tool_{index}: {} {} @payload_{index} {end}\n",
                self.marker(&tool.name),
                self.marker("<|content_invoke_tool_json|>")
            ));
            tool_rules.push(format!("tool_{index}"));
        }
        if tool_rules.is_empty() {
            return Err(grammar_err(
                "strict tool grammar requires at least one active tool",
            ));
        }
        rules.push_str(&format!("tool: {}\n", tool_rules.join(" | ")));
        if plan.single_call {
            rules.push_str(&format!("tools: tool ({restart} thinking* answer)?\n"));
        } else {
            rules.push_str(&format!(
                "tools: tool ({restart} thinking* tool)* ({restart} thinking* answer)?\n"
            ));
        }
        let ending = if plan.require_call {
            "tools"
        } else {
            "(answer | tools)"
        };
        rules.push_str(&format!("tail: thinking* {ending}\n"));
        match recipient.start {
            OutputStart::RecipientHeader => rules.push_str("start: tail\n"),
            OutputStart::RecipientFrame => rules.push_str(&format!("start: {restart} tail\n")),
            OutputStart::Reasoning => {
                rules.push_str(&format!("start: thinking_body {restart} tail\n"))
            }
            OutputStart::Content => {
                if plan.require_call {
                    return Err(grammar_err(
                        "required tool choice cannot continue a plain TMLv0 text frame",
                    ));
                }
                if has_structured_answer {
                    rules.push_str(&format!("start: @answer {end}\n"));
                } else {
                    rules.push_str("start: plain_text_body\n");
                }
            }
            OutputStart::ToolBody => {
                return Err(grammar_err(
                    "strict tool grammar cannot continue an already-opened TMLv0 tool body",
                ));
            }
        }
        self.finish_composed(rules, subgrammars)
    }

    fn compile_strict_delimited_args(
        &self,
        answer_constraint: Option<AnswerConstraint<'_>>,
        envelope: &OutputEnvelope,
        plan: &ToolGrammarPlan,
        budget: &mut ExpansionBudget,
    ) -> Result<RequestGrammar> {
        use crate::output::tagged::OutputStart;
        let delimited = envelope
            .delimited_args
            .as_ref()
            .ok_or_else(|| grammar_err("missing delimited-args output envelope"))?;
        let reasoning = delimited
            .reasoning_open
            .as_deref()
            .zip(delimited.reasoning_close.as_deref());
        let mut rules = String::from("ws: /[ \\t\\r\\n]*/\n");
        let mut subgrammars = Vec::new();
        let is_lark_answer = matches!(answer_constraint, Some(AnswerConstraint::Lark(_)));
        let has_structured_answer = self.prepare_answer_subgrammar(
            answer_constraint,
            false,
            !plan.require_call,
            &mut subgrammars,
        )?;
        if let Some((open, close)) = reasoning {
            rules.push_str(&self.delimited_region(
                "thinking_body",
                close,
                &[close, delimited.call_open.as_str()],
            ));
            rules.push_str(&format!(
                "thinking: {} thinking_body\n",
                self.marker(open)
            ));
        }
        if !plan.require_call {
            if has_structured_answer {
                rules.push_str("answer: ws @answer ws\n");
            } else {
                rules.push_str(&self.delimited_plain_answer_rule(delimited));
            }
        }
        let call_open = self.marker(&delimited.call_open);
        let args_tok = self.marker(&delimited.args_marker);
        let call_id_part = if let Some(id_marker) = delimited.call_id_marker.as_deref() {
            let call_id_tok = self.marker(id_marker);
            rules.push_str(&format!("call_id: {call_id_tok} /[A-Za-z0-9_-]{{1,64}}/\n"));
            "(call_id)? "
        } else {
            ""
        };
        let mut tool_rules = Vec::with_capacity(plan.tools.len());
        let mut has_free_payload = false;
        for (index, tool) in plan.tools.iter().enumerate() {
            let schema = match tool.constraint {
                ToolConstraint::Free => {
                    if !has_free_payload {
                        let free_schema = serde_json::json!({"type": "object"});
                        budget.value(&free_schema)?;
                        let mut payload = TopLevelGrammar::from_json_schema(free_schema)
                            .grammars
                            .remove(0);
                        payload.name = Some("free_payload".into());
                        subgrammars.push(payload);
                        has_free_payload = true;
                    }
                    None
                }
                ToolConstraint::StrictSchema(schema) => Some(schema.clone()),
                ToolConstraint::CustomGrammar {
                    syntax: "regex",
                    source,
                } => Some(serde_json::json!({
                    "type": "object",
                    "properties": {
                        "input": {
                            "type": "string",
                            "pattern": anchored_full_string_regex(source),
                        }
                    },
                    "required": ["input"],
                    "additionalProperties": false,
                })),
                ToolConstraint::CustomGrammar { .. } => Some(serde_json::json!({
                    "type": "object",
                    "properties": {
                        "input": { "type": "string" }
                    },
                    "required": ["input"],
                    "additionalProperties": false,
                })),
            };
            let payload_ref = if let Some(schema) = schema {
                budget.value(&schema)?;
                let mut payload = schema::grammar(schema).grammars.remove(0);
                payload.name = Some(format!("payload_{index}"));
                subgrammars.push(payload);
                format!("@payload_{index}")
            } else {
                "@free_payload".to_owned()
            };
            rules.push_str(&format!(
                "tool_{index}: {call_open} {} {call_id_part}{args_tok} ws {payload_ref}\n",
                serde_json::to_string(&tool.name).unwrap()
            ));
            tool_rules.push(format!("tool_{index}"));
        }
        if tool_rules.is_empty() {
            return Err(grammar_err(
                "strict tool grammar requires at least one active tool",
            ));
        }
        rules.push_str(&format!("tool: {}\n", tool_rules.join(" | ")));
        if plan.single_call {
            rules.push_str("tools: ws tool ws\n");
        } else {
            rules.push_str("tools: ws tool (ws tool)* ws\n");
        }
        let ending = if plan.require_call {
            "tools"
        } else if is_lark_answer {
            // Lark answer grammars allow grammar-valid prose before a call as well as tool-only
            // and answer-only turns.
            "(answer tools? | tools)"
        } else if has_structured_answer {
            "(answer | tools)"
        } else {
            // Plain text may be empty or introduce a call. A structured JSON answer is terminal.
            "answer tools?"
        };
        match delimited.start {
            OutputStart::Reasoning => {
                if reasoning.is_none() {
                    return Err(grammar_err(
                        "reasoning output start requires reasoning syntax",
                    ));
                }
                rules.push_str(&format!("start: thinking_body {ending}\n"));
            }
            OutputStart::Content => {
                if reasoning.is_some() {
                    rules.push_str(&format!("start: (ws thinking)? {ending}\n"));
                } else {
                    rules.push_str(&format!("start: {ending}\n"));
                }
            }
            _ => {
                return Err(grammar_err(
                    "strict tool grammar cannot continue this delimited-args output state",
                ));
            }
        }
        self.finish_composed(rules, subgrammars)
    }

    fn compile_strict_dsml(
        &self,
        answer_constraint: Option<AnswerConstraint<'_>>,
        envelope: &OutputEnvelope,
        plan: &ToolGrammarPlan,
        spaced: bool,
    ) -> Result<RequestGrammar> {
        let (dsml_id, dsml_str) = plan.dsml_token.as_ref().ok_or_else(|| {
            grammar_err("DeepSeek DSML strict tool grammar requires the DSML token")
        })?;
        let (block_tag, invoke_tag, param_tag) = if spaced {
            (" calls", " invoke", " parameter")
        } else {
            ("tool_calls", "invoke", "parameter")
        };
        let mut rules = String::from("ws: /[ \\t\\r\\n]*/\n");
        let mut subgrammars = Vec::new();
        let has_structured_answer = self.prepare_answer_subgrammar(
            answer_constraint,
            true,
            !plan.require_call,
            &mut subgrammars,
        )?;
        if !has_structured_answer && !plan.require_call {
            push_plain_answer_subgrammar(self, &mut subgrammars, &[dsml_str.as_str()], &[*dsml_id]);
        }

        let close_block = format!(
            "\"</\" <[{dsml_id}]> {}",
            serde_json::to_string(&format!("{block_tag}>")).unwrap()
        );
        let close_invoke = format!(
            "\"</\" <[{dsml_id}]> {}",
            serde_json::to_string(&format!("{invoke_tag}>")).unwrap()
        );
        let close_param_tok = format!(
            "\"</\" <[{dsml_id}]> {}",
            serde_json::to_string(&format!("{param_tag}>")).unwrap()
        );
        let param_tail = format!("{param_tag}>");

        let mut invoke_alts = Vec::new();
        let mut constrained_names = Vec::new();

        for (t_idx, tool) in plan.tools.iter().enumerate() {
            let inv_open = format!(
                "\"<\" <[{dsml_id}]> {}",
                serde_json::to_string(&format!("{invoke_tag} name=\"{}\">", tool.name)).unwrap()
            );
            match tool.constraint {
                ToolConstraint::StrictSchema(schema) => {
                    constrained_names.push(tool.name.clone());
                    if let Some(alias) = &tool.bare_alias {
                        constrained_names.push(alias.clone());
                    }
                    let empty = Map::new();
                    let props = schema
                        .get("properties")
                        .and_then(Value::as_object)
                        .unwrap_or(&empty);
                    let mut param_seq = Vec::with_capacity(props.len());
                    for (p_idx, (prop_name, prop_schema)) in props.iter().enumerate() {
                        let p_head = format!(
                            "\"<\" <[{dsml_id}]> {}",
                            serde_json::to_string(&format!(
                                "{param_tag} name=\"{prop_name}\" string="
                            ))
                            .unwrap()
                        );
                        let val_expr = match split_top_property(schema, prop_schema) {
                            SplitBranches::Pure {
                                string_branch,
                                nonstring_branch,
                            } => {
                                let mut parts = Vec::new();
                                if let Some(sb) = string_branch {
                                    let s_sub = format!("dsml_s_{t_idx}_{p_idx}");
                                    let g = build_raw_string_with_close_subgrammar(
                                        &tool.name,
                                        s_sub.clone(),
                                        &sb,
                                        ParameterClose::Dsml(*dsml_id, &param_tail),
                                        &[dsml_str.as_str()],
                                    )?;
                                    subgrammars.push(g);
                                    parts.push(format!("\"\\\"true\\\">\" @{s_sub}"));
                                }
                                if let Some(nb) = nonstring_branch {
                                    let j_ref = push_json_param_subgrammar(
                                        &mut subgrammars,
                                        format!("dsml_j_{t_idx}_{p_idx}"),
                                        schema,
                                        &nb,
                                    );
                                    parts.push(format!(
                                        "\"\\\"false\\\">\" {j_ref} {close_param_tok}"
                                    ));
                                }
                                parts.join(" | ")
                            }
                            SplitBranches::UnsupportedMixed => {
                                return Err(grammar_err(format!(
                                    "strict tool {:?} property {prop_name:?} cannot be lowered to DSML parameter syntax",
                                    tool.name
                                )));
                            }
                        };
                        let pname = format!("dsml_param_{t_idx}_{p_idx}");
                        rules.push_str(&format!("{pname}: {p_head} ({val_expr})\n"));
                        param_seq.push(pname);
                    }
                    let iname = format!("dsml_invoke_{t_idx}");
                    if param_seq.is_empty() {
                        rules.push_str(&format!("{iname}: {inv_open} ws {close_invoke}\n"));
                    } else {
                        rules.push_str(&format!(
                            "{iname}: {inv_open} ws {} ws {close_invoke}\n",
                            param_seq.join(" ws ")
                        ));
                    }
                    invoke_alts.push(iname);
                }
                ToolConstraint::CustomGrammar { syntax, source } => {
                    constrained_names.push(tool.name.clone());
                    if let Some(alias) = &tool.bare_alias {
                        constrained_names.push(alias.clone());
                    }
                    let c_sub = format!("dsml_c_{t_idx}");
                    let close = ParameterClose::Dsml(*dsml_id, &param_tail);
                    let forbidden = [dsml_str.as_str()];
                    let g = if syntax == "lark" {
                        build_custom_lark_with_close_subgrammar(
                            c_sub.clone(),
                            source,
                            close,
                            &forbidden,
                        )?
                    } else {
                        build_custom_regex_with_close_subgrammar(
                            c_sub.clone(),
                            source,
                            close,
                            &forbidden,
                        )?
                    };
                    subgrammars.push(g);
                    let p_head = format!(
                        "\"<\" <[{dsml_id}]> {}",
                        serde_json::to_string(&format!("{param_tag} name=\"input\" string=\"true\">"))
                            .unwrap()
                    );
                    let pname = format!("dsml_param_{t_idx}_0");
                    rules.push_str(&format!("{pname}: {p_head} @{c_sub}\n"));
                    let iname = format!("dsml_invoke_{t_idx}");
                    rules.push_str(&format!("{iname}: {inv_open} ws {pname} ws {close_invoke}\n"));
                    invoke_alts.push(iname);
                }
                ToolConstraint::Free => {
                    invoke_alts.push(format!("({inv_open} @dsml_free_params {close_invoke})"));
                }
            }
        }

        let need_free_params =
            plan.tools.iter().any(|t| t.constraint.is_free()) || plan.allow_undeclared;
        if need_free_params {
            let p_open = format!(
                "\"<\" <[{dsml_id}]> {}",
                serde_json::to_string(&format!("{param_tag} name=\"")).unwrap()
            );
            let param_end = serde_json::to_string(&param_tail).unwrap();
            let forbid = serde_json::to_string(dsml_str).unwrap();
            let free_lark = format!(
                "ws: /[ \\t\\r\\n]*/\n\
                 DSML_FREE_KEY: /[^\"\\r\\n]+/\n\
                 DSML_FREE_BODY: (/(?s:.*)/ & ~(/(?s:.*)/ {forbid} /(?s:.*)/)) \"</\"\n\
                 dsml_free_val: DSML_FREE_BODY <[{dsml_id}]> {param_end}\n\
                 dsml_free_param: {p_open} DSML_FREE_KEY \"\\\" string=\\\"\" (\"true\" | \"false\") \"\\\">\" dsml_free_val\n\
                 start: (ws dsml_free_param)* ws\n"
            );
            let mut fg = GrammarWithLexer::from_lark(free_lark);
            fg.name = Some("dsml_free_params".into());
            subgrammars.push(fg);
        }
        if plan.allow_undeclared {
            let excl = constrained_names
                .iter()
                .map(|n| serde_json::to_string(n).unwrap())
                .collect::<Vec<_>>()
                .join(" | ");
            let other = if excl.is_empty() {
                "OTHER: /[^\"<>\\s]+/\n".to_owned()
            } else {
                format!("OTHER: (/[^\"<>\\s]+/ & ~({excl}))\n")
            };
            let mut og = GrammarWithLexer::from_lark(format!("{other}start: OTHER\n"));
            og.name = Some("dsml_other_name".into());
            subgrammars.push(og);
            let other_open = format!(
                "\"<\" <[{dsml_id}]> {}",
                serde_json::to_string(&format!("{invoke_tag} name=\"")).unwrap()
            );
            invoke_alts.push(format!(
                "({other_open} @dsml_other_name \"\\\">\" @dsml_free_params {close_invoke})"
            ));
        }

        rules.push_str(&format!("dsml_invoke: {}\n", invoke_alts.join(" | ")));
        if plan.single_call {
            rules.push_str(&format!(
                "tool_after_open: ws dsml_invoke ws {close_block}\n"
            ));
        } else {
            rules.push_str(&format!(
                "tool_after_open: ws dsml_invoke (ws dsml_invoke)* ws {close_block}\n"
            ));
        }

        // The prose token ends at `<`; only the declared DSML token can open a call.
        let open_block_tok = format!(
            "\"<\" <[{dsml_id}]> {}",
            serde_json::to_string(&format!("{block_tag}>")).unwrap()
        );
        if has_structured_answer || plan.require_call {
            rules.push_str(&format!("tools_entry: {open_block_tok} tool_after_open\n"));
        } else {
            let forbid = serde_json::to_string(dsml_str).unwrap();
            let open_tail = serde_json::to_string(&format!("{block_tag}>")).unwrap();
            let pre_lark = format!(
                "PRE_BODY: (/(?s:.*)/ & ~(/(?s:.*)/ {forbid} /(?s:.*)/)) \"<\"\n\
                 start: PRE_BODY <[{dsml_id}]> {open_tail}\n"
            );
            let mut pg = GrammarWithLexer::from_lark(pre_lark);
            pg.name = Some("dsml_pre_tool".into());
            subgrammars.push(pg);
            rules.push_str("tools_entry: @dsml_pre_tool tool_after_open\n");
        }

        let body_branches = if plan.require_call {
            "tools_entry".to_owned()
        } else if has_structured_answer {
            "(@answer | tools_entry)".to_owned()
        } else {
            "(@plain_answer | tools_entry)".to_owned()
        };

        if envelope.tool_body_start {
            rules.push_str("start: tool_after_open ws\n");
        } else if let Some(end) = envelope.reasoning_end.as_deref() {
            let mut r_lark = self.region("reasoning", end);
            r_lark.push_str("start: reasoning\n");
            let mut rg = GrammarWithLexer::from_lark(r_lark);
            rg.name = Some("dsml_reasoning".into());
            subgrammars.push(rg);
            rules.push_str(&format!("start: @dsml_reasoning ws {body_branches} ws\n"));
        } else {
            rules.push_str(&format!("start: ws {body_branches} ws\n"));
        }
        self.finish_composed(rules, subgrammars)
    }

    fn non_marker_lt_regex(tags: &[&str], extra_first: &str) -> String {
        fn step(tails: &[&str], extra: &str) -> String {
            let mut first_chars: Vec<char> = Vec::new();
            for t in tails {
                let c = t.chars().next().unwrap();
                if !first_chars.contains(&c) {
                    first_chars.push(c);
                }
            }
            let mut excl = String::from("<");
            excl.push_str(extra);
            for &c in &first_chars {
                if c == '/' {
                    excl.push_str(r"\/");
                } else {
                    excl.push(c);
                }
            }
            let mut alts = vec![format!("[^{excl}]")];
            for c in first_chars {
                let esc = if c == '/' {
                    r"\/".to_owned()
                } else {
                    c.to_string()
                };
                let sub: Vec<&str> = tails.iter().filter_map(|t| t.strip_prefix(c)).collect();
                if sub.iter().any(|s| s.is_empty()) {
                    continue;
                }
                alts.push(format!("{esc}{}", step(&sub, "")));
            }
            format!("(?:{})", alts.join("|"))
        }
        format!("<{}", step(tags, extra_first))
    }

    fn proper_lt_prefixes(tags: &[&str]) -> String {
        let mut out = Vec::new();
        for tag in tags {
            for end in 1..tag.len() {
                let p = tag[..end].replace('/', r"\/");
                if !out.contains(&p) {
                    out.push(p);
                }
            }
        }
        format!("(?:{})", out.join("|"))
    }

    fn compile_strict_qwen(
        &self,
        answer_constraint: Option<AnswerConstraint<'_>>,
        envelope: &OutputEnvelope,
        plan: &ToolGrammarPlan,
        wrapping_newlines: bool,
        mut presentation: Option<&mut crate::output::tagged::OutputConfig>,
        budget: &mut ExpansionBudget,
    ) -> Result<RequestGrammar> {
        let mut rules = String::from("ws: /[ \\t\\r\\n]*/\n");
        let (fn_to_tc, fn_to_close, tc_to_tc, tc_to_close) =
            self.push_qwen_mention_lexemes(&mut rules, true);
        let mut subgrammars = Vec::new();
        let has_structured_answer = self.prepare_answer_subgrammar(
            answer_constraint,
            true,
            !plan.require_call,
            &mut subgrammars,
        )?;
        if !has_structured_answer && !plan.require_call {
            push_tagged_answer(
                &mut subgrammars,
                r"(?:<tool_call>|<\/tool_call>|<function=)",
            );
        }

        let wrap = if wrapping_newlines { "\"\\n\"" } else { "\"\"" };
        let close_param_str = if wrapping_newlines {
            "\n</parameter>"
        } else {
            "</parameter>"
        };
        let mut func_alts = Vec::new();
        let mut constrained_names = Vec::new();

        for (t_idx, tool) in plan.tools.iter().enumerate() {
            let fopen = serde_json::to_string(&format!("{}>", tool.name)).unwrap();
            match tool.constraint {
                ToolConstraint::StrictSchema(schema) => {
                    constrained_names.push(tool.name.clone());
                    if let Some(alias) = &tool.bare_alias {
                        constrained_names.push(alias.clone());
                    }
                    let empty = Map::new();
                    let props = schema
                        .get("properties")
                        .and_then(Value::as_object)
                        .unwrap_or(&empty);
                    let mut hints =
                        wire_hints(presentation.as_deref_mut(), &tool.name, !props.is_empty())?;
                    let mut param_seq = Vec::with_capacity(props.len());
                    for (p_idx, (prop_name, prop_schema)) in props.iter().enumerate() {
                        let split = split_top_property(schema, prop_schema);
                        if let SplitBranches::Pure {
                            string_branch,
                            nonstring_branch,
                        } = &split
                        {
                            for branch in [string_branch, nonstring_branch].into_iter().flatten() {
                                if branch != prop_schema {
                                    budget.value(branch)?;
                                }
                            }
                        }
                        let open_lit =
                            serde_json::to_string(&format!("<parameter={prop_name}>")).unwrap();
                        let pname = format!("qwen_param_{t_idx}_{p_idx}");
                        match split {
                            SplitBranches::Pure {
                                string_branch: Some(sb),
                                nonstring_branch: None,
                            } => {
                                set_wire_hint(&mut hints, prop_name, prop_schema, true);
                                let s_sub = format!("qwen_s_{t_idx}_{p_idx}");
                                let g = build_raw_string_with_close_subgrammar(
                                    &tool.name,
                                    s_sub.clone(),
                                    &sb,
                                    ParameterClose::Text(close_param_str),
                                    QWEN_FORBIDDEN_DELIMITERS,
                                )?;
                                subgrammars.push(g);
                                rules.push_str(&format!("{pname}: {open_lit} {wrap} @{s_sub}\n"));
                            }
                            SplitBranches::Pure {
                                string_branch: None,
                                nonstring_branch: Some(nb),
                            } => {
                                set_wire_hint(&mut hints, prop_name, prop_schema, false);
                                let j_ref = push_json_param_subgrammar(
                                    &mut subgrammars,
                                    format!("qwen_j_{t_idx}_{p_idx}"),
                                    schema,
                                    &nb,
                                );
                                rules.push_str(&format!(
                                    "{pname}: {open_lit} {wrap} {j_ref} {wrap} \"</parameter>\"\n"
                                ));
                            }
                            _ => {
                                return Err(grammar_err(format!(
                                    "strict tool {:?} property {prop_name:?} mixes string and non-string types, which is ambiguous in function-tag tool syntax",
                                    tool.name
                                )));
                            }
                        }
                        param_seq.push(pname);
                    }
                    let fname = format!("qwen_fn_{t_idx}");
                    if param_seq.is_empty() {
                        rules.push_str(&format!("{fname}: {fopen} ws \"</function>\"\n"));
                    } else {
                        rules.push_str(&format!(
                            "{fname}: {fopen} ws {} ws \"</function>\"\n",
                            param_seq.join(" ws ")
                        ));
                    }
                    func_alts.push(fname);
                }
                ToolConstraint::CustomGrammar { syntax, source } => {
                    constrained_names.push(tool.name.clone());
                    if let Some(alias) = &tool.bare_alias {
                        constrained_names.push(alias.clone());
                    }
                    let open_lit = serde_json::to_string("<parameter=input>").unwrap();
                    let pname = format!("qwen_param_{t_idx}_0");
                    let c_sub = format!("qwen_c_{t_idx}");
                    let close = ParameterClose::Text(close_param_str);
                    let forbidden = QWEN_FORBIDDEN_DELIMITERS;
                    let g = if syntax == "lark" {
                        build_custom_lark_with_close_subgrammar(
                            c_sub.clone(),
                            source,
                            close,
                            forbidden,
                        )?
                    } else {
                        build_custom_regex_with_close_subgrammar(
                            c_sub.clone(),
                            source,
                            close,
                            forbidden,
                        )?
                    };
                    subgrammars.push(g);
                    rules.push_str(&format!("{pname}: {open_lit} {wrap} @{c_sub}\n"));
                    let fname = format!("qwen_fn_{t_idx}");
                    rules.push_str(&format!("{fname}: {fopen} ws {pname} ws \"</function>\"\n"));
                    func_alts.push(fname);
                }
                ToolConstraint::Free => {
                    func_alts.push(format!(
                        "({fopen} ws QWEN_PARAMETER_OPEN @qwen_free_body) | ({fopen} ws \"</function>\")"
                    ));
                }
            }
        }

        if plan.tools.iter().any(|t| t.constraint.is_free()) || plan.allow_undeclared {
            let mut fb = GrammarWithLexer::from_lark(format!(
                "{}start: qwen_free_body\n",
                self.delimited_region(
                    "qwen_free_body",
                    "</function>",
                    &["</function>", "</tool_call>", "<tool_call>", "<function="]
                )
            ));
            fb.name = Some("qwen_free_body".into());
            subgrammars.push(fb);
        }
        if plan.allow_undeclared {
            let excl = constrained_names
                .iter()
                .map(|n| serde_json::to_string(&format!("{n}>")).unwrap())
                .collect::<Vec<_>>()
                .join(" | ");
            let other = if excl.is_empty() {
                // Unreachable from a request (the compiler runs only with an active strict
                // tool), but an empty exclusion would emit `~()`, which is not a regex.
                "OTHER: /[^>\\s<]+>/\n".to_owned()
            } else {
                format!("OTHER: (/[^>\\s<]+>/ & ~({excl}))\n")
            };
            let mut og = GrammarWithLexer::from_lark(format!("{other}start: OTHER\n"));
            og.name = Some("qwen_other_name".into());
            subgrammars.push(og);
            func_alts.push("(@qwen_other_name /[ \\t\\r\\n]*/ QWEN_PARAMETER_OPEN @qwen_free_body) | (@qwen_other_name /[ \\t\\r\\n]*/ \"</function>\")".into());
        }

        // A checkpoint may reserve the call delimiters as special tokens, which text
        // literals cannot match.
        rules.push_str(&format!(
            "qwen_fn_tail: {}\n\
             qwen_invocation: \"<function=\" qwen_fn_tail\n\
             tool_after_open: ws qwen_invocation ws {}\n\
             tool: {} tool_after_open | qwen_invocation\n",
            func_alts.join(" | "),
            self.marker("</tool_call>"),
            self.marker("<tool_call>"),
        ));
        let tail_tools = if plan.single_call { "" } else { " (ws tool)*" };
        rules.push_str(&format!("tools: tool{tail_tools}\n"));

        let tools_entry = if has_structured_answer {
            "tools".to_owned()
        } else {
            self.push_qwen_pre_subgrammars(&mut subgrammars);
            rules.push_str(&format!(
                "tools_from_prose: @qwen_pre_tc tool_after_open{tail_tools} | @qwen_pre_fn qwen_fn_tail{tail_tools} | qwen_invocation{tail_tools}\n"
            ));
            "tools_from_prose".to_owned()
        };

        let body_branches = if plan.require_call {
            tools_entry
        } else if has_structured_answer {
            format!("(@answer | {tools_entry})")
        } else {
            let tc_prose = |tc_self: &str, fn_self: &str, close_self: &str, tail: &str| {
                format!(
                    "ws /[^<\\s]/ {tail} | ws QWEN_NONCALL_TOOL_LT {tail} | ws {tc_to_tc} {tc_self} | ws QWEN_TC_TO_FN {fn_self} | ws {tc_to_close} {close_self}"
                )
            };
            let fn_prose = |tc_self: &str, fn_self: &str, close_self: &str, tail: &str| {
                format!(
                    "QWEN_MENTION_TEXT {tail} | QWEN_MENTION_HEADER QWEN_MARKUP {tail} | QWEN_MENTION_SPACE QWEN_MARKUP {tail} | QWEN_MENTION_HEADER QWEN_NONCALL_FUNCTION_LT {tail} | QWEN_MENTION_SPACE QWEN_NONCALL_FUNCTION_LT {tail} | QWEN_MENTION_HEADER {fn_to_tc} {tc_self} | QWEN_MENTION_SPACE {fn_to_tc} {tc_self} | QWEN_MENTION_HEADER QWEN_FN_TO_FN {fn_self} | QWEN_MENTION_SPACE QWEN_FN_TO_FN {fn_self} | QWEN_MENTION_HEADER {fn_to_close} {close_self} | QWEN_MENTION_SPACE {fn_to_close} {close_self} | \">\""
                )
            };
            let close_prose = |tc_self: &str, fn_self: &str, close_self: &str, tail: &str| {
                format!(
                    "ws /[^<\\s]/ {tail} | ws QWEN_NONCALL_TOOL_LT {tail} | ws {tc_to_tc} {tc_self} | ws QWEN_CLOSE_TO_FN {fn_self} | ws {tc_to_close} {close_self} | /[ \\t\\r\\n]*/"
                )
            };
            let post_call_tail = if plan.single_call {
                format!(
                    "ws /[^<\\s]/ qwen_after | ws QWEN_NONCALL_TOOL_LT qwen_after | ws {tc_to_tc} qwen_after_tc | ws QWEN_CLOSE_TO_FN qwen_after_fn | ws {tc_to_close} qwen_after_close"
                )
            } else {
                format!(
                    "ws /[^<\\s]/ qwen_body | ws QWEN_NONCALL_TOOL_LT qwen_body | ws {tc_to_tc} qwen_body_tc | ws QWEN_CLOSE_TO_FN qwen_body_fn | ws {tc_to_close} qwen_body_close"
                )
            };
            rules.push_str(&format!(
                "qwen_post_call: {post_call_tail}\n\
                 qwen_body: @plain_answer | qwen_invocation{tail_tools} | qwen_invocation qwen_post_call | @qwen_pre_tc qwen_body_tc | @qwen_pre_fn qwen_body_fn | @qwen_pre_close qwen_body_close\n\
                 qwen_body_tc: tool_after_open{tail_tools} | tool_after_open qwen_post_call | {body_tc}\n\
                 qwen_body_fn: qwen_fn_tail{tail_tools} | qwen_fn_tail qwen_post_call | {body_fn}\n\
                 qwen_body_close: {body_close}\n\
                 qwen_after: @plain_answer | @qwen_pre_tc qwen_after_tc | @qwen_pre_fn qwen_after_fn | @qwen_pre_close qwen_after_close\n\
                 qwen_after_tc: {after_tc}\n\
                 qwen_after_fn: {after_fn}\n\
                 qwen_after_close: {after_close}\n",
                body_tc = tc_prose("qwen_body_tc", "qwen_body_fn", "qwen_body_close", "qwen_body"),
                body_fn = fn_prose("qwen_body_tc", "qwen_body_fn", "qwen_body_close", "qwen_body"),
                body_close = close_prose("qwen_body_tc", "qwen_body_fn", "qwen_body_close", "qwen_body"),
                after_tc = tc_prose("qwen_after_tc", "qwen_after_fn", "qwen_after_close", "qwen_after"),
                after_fn = fn_prose("qwen_after_tc", "qwen_after_fn", "qwen_after_close", "qwen_after"),
                after_close = close_prose("qwen_after_tc", "qwen_after_fn", "qwen_after_close", "qwen_after"),
            ));
            "qwen_body".to_owned()
        };

        if envelope.tool_body_start {
            rules.push_str(&format!("start: tool_after_open{tail_tools} ws\n"));
        } else if let Some(end) = envelope.reasoning_end.as_deref() {
            if envelope.tool_ends_reasoning {
                let mut rd = GrammarWithLexer::from_lark(format!(
                    "{}start: reasoning_done\n",
                    self.delimited_region("reasoning_done", end, &[end, "<tool_call>"])
                ));
                rd.name = Some("qwen_rdone".into());
                subgrammars.push(rd);
                let mut rt = GrammarWithLexer::from_lark(format!(
                    "{}start: reasoning_tool\n",
                    self.delimited_region("reasoning_tool", "<tool_call>", &[end, "<tool_call>"])
                ));
                rt.name = Some("qwen_rtool".into());
                subgrammars.push(rt);
                rules.push_str(&format!(
                    "start: (@qwen_rdone ws {body_branches} | @qwen_rtool tool_after_open{tail_tools}) ws\n"
                ));
            } else {
                let mut rg = GrammarWithLexer::from_lark(format!(
                    "{}start: reasoning\n",
                    self.region("reasoning", end)
                ));
                rg.name = Some("qwen_reasoning".into());
                subgrammars.push(rg);
                rules.push_str(&format!("start: @qwen_reasoning ws {body_branches} ws\n"));
            }
        } else {
            rules.push_str(&format!("start: ws {body_branches} ws\n"));
        }
        self.finish_composed(rules, subgrammars)
    }

    fn compile_argument_tag_calls(
        &self,
        dialect: &ArgumentTagDialect<'_>,
        plan: &ToolGrammarPlan,
        mut presentation: Option<&mut crate::output::tagged::OutputConfig>,
        rules: &mut String,
        subgrammars: &mut Vec<GrammarWithLexer>,
    ) -> Result<(Vec<String>, Vec<String>)> {
        let prefix = dialect.prefix;
        let upper = dialect.upper;
        let key_open_rule = self.marker(dialect.key_open);
        let key_close_rule = self.marker(dialect.key_close);
        let val_open_rule = self.marker(dialect.val_open);
        let val_close_id = self.token_id(dialect.val_close);
        let val_close_rule = self.marker(dialect.val_close);
        let val_close_param = match val_close_id {
            Some(id) => ParameterClose::Token(id),
            None => ParameterClose::Text(dialect.val_close),
        };
        let call_close_rule = self.marker(dialect.call_close);
        let mut call_alts = Vec::new();
        let invalid_name = |name: &str| {
            name.is_empty()
                || name
                    .chars()
                    .any(|c| c == '<' || c == '>' || c.is_whitespace())
        };

        for (t_idx, tool) in plan.tools.iter().enumerate() {
            if invalid_name(&tool.name) || tool.bare_alias.as_deref().is_some_and(invalid_name) {
                return Err(grammar_err(format!(
                    "tool {:?} name contains characters unsupported by {} argument-tag framing",
                    tool.name, dialect.label
                )));
            }
            let nlit = serde_json::to_string(&tool.name).unwrap();
            match tool.constraint {
                ToolConstraint::StrictSchema(schema) => {
                    let empty = Map::new();
                    let props = schema
                        .get("properties")
                        .and_then(Value::as_object)
                        .unwrap_or(&empty);
                    let mut hints =
                        wire_hints(presentation.as_deref_mut(), &tool.name, !props.is_empty())?;
                    let mut param_seq = Vec::with_capacity(props.len());
                    for (p_idx, (prop_name, prop_schema)) in props.iter().enumerate() {
                        let prop_lit = serde_json::to_string(prop_name).unwrap();
                        let open_head =
                            format!("{key_open_rule} {prop_lit} {key_close_rule} {val_open_rule}");
                        let pname = format!("{prefix}_param_{t_idx}_{p_idx}");
                        match split_top_property(schema, prop_schema) {
                            SplitBranches::Pure {
                                string_branch: Some(sb),
                                nonstring_branch: None,
                            } => {
                                set_wire_hint(&mut hints, prop_name, prop_schema, true);
                                let s_sub = format!("{prefix}_s_{t_idx}_{p_idx}");
                                let g = build_raw_string_with_close_subgrammar(
                                    &tool.name,
                                    s_sub.clone(),
                                    &sb,
                                    val_close_param,
                                    dialect.forbidden_closes,
                                )?;
                                subgrammars.push(g);
                                rules.push_str(&format!("{pname}: {open_head} @{s_sub}\n"));
                            }
                            SplitBranches::Pure {
                                string_branch: None,
                                nonstring_branch: Some(nb),
                            } => {
                                set_wire_hint(&mut hints, prop_name, prop_schema, false);
                                let j_ref = push_json_param_subgrammar(
                                    subgrammars,
                                    format!("{prefix}_j_{t_idx}_{p_idx}"),
                                    schema,
                                    &nb,
                                );
                                rules.push_str(&format!(
                                    "{pname}: {open_head} {j_ref} {val_close_rule}\n"
                                ));
                            }
                            _ => {
                                return Err(grammar_err(format!(
                                    "strict tool {:?} property {prop_name:?} mixes string and non-string types, which is ambiguous in {} argument-tag syntax",
                                    tool.name, dialect.label
                                )));
                            }
                        }
                        param_seq.push(pname);
                    }
                    let cname = format!("{prefix}_call_{t_idx}");
                    if param_seq.is_empty() {
                        rules.push_str(&format!("{cname}: ws {nlit} ws {call_close_rule}\n"));
                    } else {
                        rules.push_str(&format!(
                            "{cname}: ws {nlit} ws {} ws {call_close_rule}\n",
                            param_seq.join(" ws ")
                        ));
                    }
                    call_alts.push(cname);
                }
                ToolConstraint::CustomGrammar { syntax, source } => {
                    let open_head =
                        format!("{key_open_rule} \"input\" {key_close_rule} {val_open_rule}");
                    let pname = format!("{prefix}_param_{t_idx}_0");
                    let c_sub = format!("{prefix}_c_{t_idx}");
                    let close = val_close_param;
                    let forbidden = dialect.forbidden_closes;
                    let g = if syntax == "lark" {
                        build_custom_lark_with_close_subgrammar(
                            c_sub.clone(),
                            source,
                            close,
                            forbidden,
                        )?
                    } else {
                        build_custom_regex_with_close_subgrammar(
                            c_sub.clone(),
                            source,
                            close,
                            forbidden,
                        )?
                    };
                    subgrammars.push(g);
                    rules.push_str(&format!("{pname}: {open_head} @{c_sub}\n"));
                    let cname = format!("{prefix}_call_{t_idx}");
                    rules.push_str(&format!(
                        "{cname}: ws {nlit} ws {pname} ws {call_close_rule}\n"
                    ));
                    call_alts.push(cname);
                }
                ToolConstraint::Free => {
                    call_alts.push(format!("(ws {nlit} @{prefix}_free_tail)"));
                }
            }
        }

        if plan.tools.iter().any(|t| t.constraint.is_free()) || plan.allow_undeclared {
            let key_close_rx = dialect.key_close.replace('/', r"\/");
            let forbidden_union = dialect
                .forbidden_closes
                .iter()
                .map(|s| serde_json::to_string(s).unwrap())
                .collect::<Vec<_>>()
                .join(" | ");
            let free_val_rule = match val_close_id {
                Some(id) => format!("{prefix}_free_val: {upper}_FREE_BODY <[{id}]>\n"),
                None => format!(
                    "{prefix}_free_val[suffix={}]: {upper}_FREE_BODY\n",
                    serde_json::to_string(dialect.val_close).unwrap()
                ),
            };
            let mut fg = GrammarWithLexer::from_lark(format!(
                "ws: /[ \\t\\r\\n]*/\n\
                 {upper}_FREE_KEY: (/[^<]+/ & ~(/.*{key_close_rx}.*/))\n\
                 {upper}_FREE_BODY: (/(?s:.*)/ & ~(/(?s:.*)/ ({forbidden_union}) /(?s:.*)/))\n\
                 {free_val_rule}\
                 {prefix}_free_arg: {key_open_rule} {upper}_FREE_KEY {key_close_rule} ws {val_open_rule} {prefix}_free_val\n\
                 start: (ws {prefix}_free_arg)* ws {call_close_rule}\n"
            ));
            fg.name = Some(format!("{prefix}_free_tail"));
            subgrammars.push(fg);
        }

        let mut all_declared = Vec::new();
        for tool in &plan.tools {
            let lit = serde_json::to_string(&tool.name).unwrap();
            if !all_declared.contains(&lit) {
                all_declared.push(lit);
            }
            if !tool.constraint.is_free()
                && let Some(alias) = &tool.bare_alias
            {
                let alias_lit = serde_json::to_string(alias).unwrap();
                if !all_declared.contains(&alias_lit) {
                    all_declared.push(alias_lit);
                }
            }
        }
        if dialect.always_emit_undeclared || plan.allow_undeclared {
            if all_declared.is_empty() {
                rules.push_str(&format!("{upper}_UNDECLARED_NAME: /[^<>\\s]+/\n"));
            } else {
                rules.push_str(&format!(
                    "{upper}_UNDECLARED_NAME: (/[^<>\\s]+/ & ~({}))\n",
                    all_declared.join(" | ")
                ));
            }
        }
        if plan.allow_undeclared {
            call_alts.push(format!("(ws {upper}_UNDECLARED_NAME @{prefix}_free_tail)"));
        }
        Ok((call_alts, all_declared))
    }

    fn compile_strict_glm(
        &self,
        answer_constraint: Option<AnswerConstraint<'_>>,
        envelope: &OutputEnvelope,
        plan: &ToolGrammarPlan,
        presentation: Option<&mut crate::output::tagged::OutputConfig>,
    ) -> Result<RequestGrammar> {
        let mut rules = String::from("GLM_WS1: /\\s+/\nws: GLM_WS1?\n");
        let mut subgrammars = Vec::new();
        let has_structured_answer = self.prepare_answer_subgrammar(
            answer_constraint,
            true,
            !plan.require_call,
            &mut subgrammars,
        )?;
        if !has_structured_answer {
            push_tagged_answer(&mut subgrammars, r"<tool_call>");
        }

        let tc_open_id = self.token_id("<tool_call>");
        let tc_open_rule = self.marker("<tool_call>");
        let (call_alts, all_declared) = self.compile_argument_tag_calls(
            &GLM_ARGUMENT_TAG_DIALECT,
            plan,
            presentation,
            &mut rules,
            &mut subgrammars,
        )?;

        rules.push_str(&format!(
            "tool_after_open: {}\n\
             tool: {tc_open_rule} tool_after_open\n",
            call_alts.join(" | ")
        ));
        let tail_tools = if plan.single_call { "" } else { " (ws tool)*" };
        rules.push_str(&format!("tools: tool{tail_tools}\n"));

        let body_branches = if has_structured_answer {
            if plan.require_call {
                "tools".to_owned()
            } else {
                "(@answer | tools)".to_owned()
            }
        } else {
            let mut name_alts = all_declared;
            name_alts.push("GLM_UNDECLARED_NAME".into());
            let (immed_pre_tc, bad_pre_tc) = self.push_glm_mention_prelude(
                &mut rules,
                &mut subgrammars,
                &name_alts.join(" | "),
                tc_open_id,
                &tc_open_rule,
            );
            let post_call = if plan.single_call {
                format!(
                    "(ws GLM_PROSE_CHAR glm_after | ws \">\" glm_after | ws GLM_IMMED_LT glm_after | ws {immed_pre_tc} glm_after_mention | ws {tc_open_rule} glm_after_mention)?"
                )
            } else {
                format!(
                    "(ws GLM_PROSE_CHAR glm_body | ws \">\" glm_body | ws GLM_IMMED_LT glm_body | ws {immed_pre_tc} glm_after_tc | ws {tc_open_rule} glm_after_tc)?"
                )
            };
            let body_mention = Self::glm_mention_step(
                &immed_pre_tc,
                &bad_pre_tc,
                &tc_open_rule,
                "glm_after_tc",
                "glm_body",
            );
            rules.push_str(&format!(
                "glm_call_seq: tool_after_open {post_call}\n\
                 glm_body: @plain_answer | @glm_pre_tc glm_after_tc\n\
                 glm_after_tc: glm_call_seq | {body_mention}\n"
            ));

            if plan.require_call {
                let req_mention = Self::glm_mention_step(
                    &immed_pre_tc,
                    &bad_pre_tc,
                    &tc_open_rule,
                    "glm_req_after_tc",
                    "glm_req_body",
                );
                rules.push_str(&format!(
                    "glm_req_body: @glm_pre_tc glm_req_after_tc\n\
                     glm_req_after_tc: glm_call_seq | {req_mention}\n"
                ));
                "glm_req_body".to_owned()
            } else {
                "glm_body".to_owned()
            }
        };

        if envelope.tool_body_start {
            rules.push_str(&format!("start: tool_after_open{tail_tools} ws\n"));
        } else if let Some(end) = envelope.reasoning_end.as_deref() {
            let mut rg = GrammarWithLexer::from_lark(format!(
                "{}start: reasoning\n",
                self.region("reasoning", end)
            ));
            rg.name = Some("glm_reasoning".into());
            subgrammars.push(rg);
            rules.push_str(&format!("start: @glm_reasoning ws {body_branches} ws\n"));
        } else {
            rules.push_str(&format!("start: ws {body_branches} ws\n"));
        }
        self.finish_composed(rules, subgrammars)
    }

    fn compile_strict_hy_argument_tags(
        &self,
        answer_constraint: Option<AnswerConstraint<'_>>,
        envelope: &OutputEnvelope,
        plan: &ToolGrammarPlan,
        presentation: Option<&mut crate::output::tagged::OutputConfig>,
    ) -> Result<RequestGrammar> {
        let mut rules = String::from("HY_WS1: /\\s+/\nws: HY_WS1?\n");
        let mut subgrammars = Vec::new();
        let has_structured_answer = self.prepare_answer_subgrammar(
            answer_constraint,
            true,
            !plan.require_call && !envelope.tool_body_start,
            &mut subgrammars,
        )?;
        if !envelope.tool_body_start && !has_structured_answer {
            push_tagged_answer(
                &mut subgrammars,
                r"(?:<tool_calls:opensource>|<tool_call:opensource>)",
            );
        }

        let outer_open_id = self.token_id("<tool_calls:opensource>");
        let inner_open_id = self.token_id("<tool_call:opensource>");
        let outer_open_rule = self.marker("<tool_calls:opensource>");
        let outer_close_rule = self.marker("</tool_calls:opensource>");
        let inner_open_rule = self.marker("<tool_call:opensource>");
        let (call_alts, _) = self.compile_argument_tag_calls(
            &HY_ARGUMENT_TAG_DIALECT,
            plan,
            presentation,
            &mut rules,
            &mut subgrammars,
        )?;
        if call_alts.is_empty() {
            return Err(grammar_err(
                "strict Hy argument-tag tool grammar requires at least one tool",
            ));
        }

        rules.push_str(&format!(
            "hy_call_after_open: {}\n\
             hy_single_call: {inner_open_rule} hy_call_after_open\n",
            call_alts.join(" | ")
        ));
        let tail_blocks = if plan.single_call {
            rules.push_str(&format!(
                "hy_calls_after_open: ws hy_single_call ws {outer_close_rule}\n\
                 tool_block: {outer_open_rule} hy_calls_after_open | hy_single_call\n\
                 tools: tool_block\n"
            ));
            ""
        } else {
            rules.push_str(&format!(
                "hy_calls_after_open: ws hy_single_call (ws hy_single_call)* ws {outer_close_rule}\n\
                 tool_block: {outer_open_rule} hy_calls_after_open | hy_single_call\n\
                 tools: tool_block (ws tool_block)*\n"
            ));
            " (ws tool_block)*"
        };

        if envelope.tool_body_start {
            rules.push_str(&format!("start: hy_calls_after_open{tail_blocks} ws\n"));
            return self.finish_composed(rules, subgrammars);
        }

        let body_branches = if has_structured_answer {
            if plan.require_call {
                "tools".to_owned()
            } else {
                "(@answer | tools)".to_owned()
            }
        } else {
            let pre_outer_end = match outer_open_id {
                Some(id) => format!("start: PRE <[{id}]>\n"),
                None => "start[suffix=\"<tool_calls:opensource>\"]: PRE\n".to_owned(),
            };
            let mut pre_outer = GrammarWithLexer::from_lark(format!(
                "PRE: (/(?s:.*)/ & ~(/(?s:.*)/ (\"<tool_calls:opensource>\" | \"<tool_call:opensource>\") /(?s:.*)/))\n\
                 {pre_outer_end}"
            ));
            pre_outer.name = Some("hy_pre_outer".into());
            subgrammars.push(pre_outer);
            let pre_inner_end = match inner_open_id {
                Some(id) => format!("start: PRE <[{id}]>\n"),
                None => "start[suffix=\"<tool_call:opensource>\"]: PRE\n".to_owned(),
            };
            let mut pre_inner = GrammarWithLexer::from_lark(format!(
                "PRE: (/(?s:.*)/ & ~(/(?s:.*)/ (\"<tool_calls:opensource>\" | \"<tool_call:opensource>\") /(?s:.*)/))\n\
                 {pre_inner_end}"
            ));
            pre_inner.name = Some("hy_pre_inner".into());
            subgrammars.push(pre_inner);
            rules.push_str(&format!(
                "hy_call_from_prose: (@hy_pre_outer hy_calls_after_open | @hy_pre_inner hy_call_after_open){tail_blocks} (ws @plain_answer)?\n"
            ));
            if plan.require_call {
                "hy_call_from_prose".to_owned()
            } else {
                "(@plain_answer | hy_call_from_prose)".to_owned()
            }
        };

        if let Some(end) = envelope.reasoning_end.as_deref() {
            if envelope.tool_ends_reasoning {
                let mut rd = GrammarWithLexer::from_lark(format!(
                    "{}start: reasoning_done\n",
                    self.hy_reasoning_region("reasoning_done", end, end)
                ));
                rd.name = Some("hy_rdone".into());
                subgrammars.push(rd);
                let mut rt = GrammarWithLexer::from_lark(format!(
                    "{}start: reasoning_tool\n",
                    self.hy_reasoning_region("reasoning_tool", end, "<tool_calls:opensource>")
                ));
                rt.name = Some("hy_rtool".into());
                subgrammars.push(rt);
                rules.push_str(&format!(
                    "start: (@hy_rdone ws {body_branches} | @hy_rtool hy_calls_after_open{tail_blocks}) ws\n"
                ));
            } else {
                let mut rg = GrammarWithLexer::from_lark(format!(
                    "{}start: reasoning\n",
                    self.region("reasoning", end)
                ));
                rg.name = Some("hy_reasoning".into());
                subgrammars.push(rg);
                rules.push_str(&format!("start: @hy_reasoning ws {body_branches} ws\n"));
            }
        } else {
            rules.push_str(&format!("start: ws {body_branches} ws\n"));
        }
        self.finish_composed(rules, subgrammars)
    }

    fn compile_forced_atem(
        &self,
        answer_constraint: Option<AnswerConstraint<'_>>,
        envelope: &OutputEnvelope,
        plan: &ToolGrammarPlan,
    ) -> Result<RequestGrammar> {
        use crate::output::tagged::OutputStart;
        if !plan.require_call
            || plan
                .tools
                .iter()
                .any(|tool| matches!(tool.constraint, ToolConstraint::StrictSchema(_)))
        {
            return Err(grammar_err(
                "strict function tool schemas are not supported for Atem tool syntax",
            ));
        }
        let recipient = envelope
            .recipient
            .as_ref()
            .ok_or_else(|| grammar_err("missing ATEM recipient envelope"))?;
        if plan.tools.is_empty() {
            return Err(grammar_err(
                "strict tool grammar requires at least one active tool",
            ));
        }
        let mut subgrammars = Vec::new();
        self.prepare_answer_subgrammar(answer_constraint, false, false, &mut subgrammars)?;

        let mut eom_body = GrammarWithLexer::from_lark(format!(
            "{}start: atem_eom_body\n",
            self.delimited_region(
                "atem_eom_body",
                "<|eom|>",
                &["<|eom|>", "<|eot|>", "<|start|>", "<|message|>"]
            )
        ));
        eom_body.name = Some("atem_eom_body".into());
        subgrammars.push(eom_body);

        let param_open = serde_json::to_string("<atem:parameter name=\"").unwrap();
        let attr_close = serde_json::to_string("\">").unwrap();
        let invoke_close = self.marker("</atem:invoke>");
        let mut free_params = GrammarWithLexer::from_lark(format!(
            "ws: /[ \\t\\r\\n]*/\n\
             ATEM_PARAM_KEY: /[^\"\\r\\n<>]+/\n\
             {}\
             atem_param: {param_open} ATEM_PARAM_KEY {attr_close} atem_param_val\n\
             start: ws (atem_param ws)* {invoke_close}\n",
            self.delimited_region(
                "atem_param_val",
                "</atem:parameter>",
                &["</atem:parameter>", "<|eom|>", "<|eot|>", "<|start|>", "<|message|>"]
            ),
        ));
        free_params.name = Some("atem_free_params".into());
        subgrammars.push(free_params);

        let message = self.marker("<|message|>");
        let restart = format!("{} {}", self.marker("<|start|>"), self.marker("assistant"));
        let resume = format!("{} {restart}", self.marker("<|eom|>"));
        let open = self.marker("<atem:function_calls>");
        let close = self.marker("</atem:function_calls>");
        let to_prefix = self.marker(" to=");
        let invoke_open = serde_json::to_string("<atem:invoke name=\"").unwrap();

        let mut rules = format!(
            "ws: /[ \\t\\r\\n]*/\n\
             resume: {resume}\n\
             reasoning: {to_prefix} \"self\" {message} @atem_eom_body {restart}\n\
             commentary: {to_prefix} \"commentary\" {message} @atem_eom_body {restart}\n\
             atem_invoke_open: {invoke_open}\n"
        );

        let mut recipient_branches = Vec::with_capacity(plan.tools.len() + 1);
        let mut generic_names = Vec::with_capacity(plan.tools.len());
        for (index, tool) in plan.tools.iter().enumerate() {
            if tool.name.is_empty() {
                return Err(grammar_err("ATEM tool name must not be empty"));
            }
            let escaped = super::escape_atem_attr(&tool.name);
            let escaped_lit = serde_json::to_string(&escaped).unwrap();
            generic_names.push(escaped_lit.clone());
            if is_safe_atem_recipient(&tool.name) {
                let name_lit = serde_json::to_string(&tool.name).unwrap();
                rules.push_str(&format!(
                    "named_tool_{index}: {name_lit} {message} {open} ws atem_invoke_open {escaped_lit} {attr_close} @atem_free_params ws {close}\n"
                ));
                recipient_branches.push(format!("named_tool_{index}"));
            }
        }
        rules.push_str(&format!(
            "generic_invoke_name: {}\n\
             generic_tool: \"tool\" {message} {open} ws atem_invoke_open generic_invoke_name {attr_close} @atem_free_params ws {close}\n",
            generic_names.join(" | ")
        ));
        recipient_branches.push("generic_tool".into());
        rules.push_str(&format!(
            "tool: {to_prefix} ({})\n",
            recipient_branches.join(" | ")
        ));
        if plan.single_call {
            rules.push_str("tools: tool\n");
        } else {
            rules.push_str("tools: tool (resume (reasoning | commentary)* tool)*\n");
        }
        rules.push_str("tail: (reasoning | commentary)* tools\n");
        match recipient.start {
            OutputStart::RecipientHeader => rules.push_str("start: tail\n"),
            OutputStart::RecipientFrame => rules.push_str(&format!("start: {restart} tail\n")),
            OutputStart::Reasoning => {
                rules.push_str(&format!("start: @atem_eom_body {restart} tail\n"))
            }
            OutputStart::Content => {
                return Err(grammar_err(
                    "required tool choice cannot continue a plain ATEM text frame",
                ));
            }
            OutputStart::ToolBody => {
                return Err(grammar_err(
                    "forced ATEM tool grammar cannot continue an already-opened tool body",
                ));
            }
        }
        self.finish_composed(rules, subgrammars)
    }

    fn compile_strict_xml_function(
        &self,
        answer_constraint: Option<AnswerConstraint<'_>>,
        envelope: &OutputEnvelope,
        plan: &ToolGrammarPlan,
        mut presentation: Option<&mut crate::output::tagged::OutputConfig>,
        budget: &mut ExpansionBudget,
    ) -> Result<RequestGrammar> {
        let mut rules = String::from("ws: /[ \\t\\r\\n]*/\n");
        let mut subgrammars = Vec::new();
        let has_structured_answer = self.prepare_answer_subgrammar(
            answer_constraint,
            true,
            !plan.require_call,
            &mut subgrammars,
        )?;
        if !has_structured_answer && !plan.require_call {
            push_tagged_answer(&mut subgrammars, r"<function[ \t\r\n]*name[ \t\r\n]*=");
        }

        let fn_open_id = self.token_id("<function");
        let fn_open_tok = self.marker("<function");
        let fn_close_tok = self.marker("</function>");
        let param_open_tok = self.marker("<param");
        let param_close_id = self.token_id("</param>");
        let param_close_tok = self.marker("</param>");
        let plain_close = match param_close_id {
            Some(id) => ParameterClose::Token(id),
            None => ParameterClose::Text("</param>"),
        };
        let (cdata_close, cdata_tail) = match param_close_id {
            Some(id) => (ParameterClose::Text("]]>"), format!(" <[{id}]>")),
            None => (ParameterClose::Text("]]></param>"), String::new()),
        };

        let mut func_alts = Vec::new();
        let mut constrained_names = Vec::new();

        for (t_idx, tool) in plan.tools.iter().enumerate() {
            if tool.name.is_empty()
                || tool.name.contains(['"', '<', '>', '\r', '\n'])
                || tool
                    .bare_alias
                    .as_ref()
                    .is_some_and(|a| a.is_empty() || a.contains(['"', '<', '>', '\r', '\n']))
            {
                return Err(grammar_err(format!(
                    "tool {:?} name contains characters unsupported by XML function attribute framing",
                    tool.name
                )));
            }
            let name_close = serde_json::to_string(&format!("{}\">", tool.name)).unwrap();
            match tool.constraint {
                ToolConstraint::StrictSchema(schema) => {
                    constrained_names.push(tool.name.clone());
                    if let Some(alias) = &tool.bare_alias {
                        constrained_names.push(alias.clone());
                    }
                    let empty = Map::new();
                    let props = schema
                        .get("properties")
                        .and_then(Value::as_object)
                        .unwrap_or(&empty);
                    let mut hints =
                        wire_hints(presentation.as_deref_mut(), &tool.name, !props.is_empty())?;
                    let mut param_seq = Vec::with_capacity(props.len());
                    for (p_idx, (prop_name, prop_schema)) in props.iter().enumerate() {
                        let split = split_top_property(schema, prop_schema);
                        if let SplitBranches::Pure {
                            string_branch,
                            nonstring_branch,
                        } = &split
                        {
                            for branch in [string_branch, nonstring_branch].into_iter().flatten() {
                                if branch != prop_schema {
                                    budget.value(branch)?;
                                }
                            }
                        }
                        let param_head = format!(
                            "{param_open_tok} {}",
                            serde_json::to_string(&format!(" name=\"{prop_name}\">")).unwrap()
                        );
                        let pname = format!("xml_param_{t_idx}_{p_idx}");
                        match split {
                            SplitBranches::Pure {
                                string_branch: Some(sb),
                                nonstring_branch: None,
                            } => {
                                set_wire_hint(&mut hints, prop_name, prop_schema, true);
                                let s_sub = format!("xml_s_{t_idx}_{p_idx}");
                                let g = build_xml_string_param_subgrammar(
                                    &tool.name,
                                    s_sub.clone(),
                                    &sb,
                                    param_close_id,
                                )?;
                                subgrammars.push(g);
                                rules.push_str(&format!("{pname}: {param_head} @{s_sub}\n"));
                            }
                            SplitBranches::Pure {
                                string_branch: None,
                                nonstring_branch: Some(nb),
                            } => {
                                set_wire_hint(&mut hints, prop_name, prop_schema, false);
                                let j_ref = push_json_param_subgrammar(
                                    &mut subgrammars,
                                    format!("xml_j_{t_idx}_{p_idx}"),
                                    schema,
                                    &nb,
                                );
                                rules.push_str(&format!(
                                    "{pname}: {param_head} {j_ref} {param_close_tok}\n"
                                ));
                            }
                            _ => {
                                return Err(grammar_err(format!(
                                    "strict tool {:?} property {prop_name:?} mixes string and non-string types, which is ambiguous in XML function-tag tool syntax",
                                    tool.name
                                )));
                            }
                        }
                        param_seq.push(pname);
                    }
                    let fname = format!("xml_fn_{t_idx}");
                    if param_seq.is_empty() {
                        rules.push_str(&format!("{fname}: {name_close} ws {fn_close_tok}\n"));
                    } else {
                        rules.push_str(&format!(
                            "{fname}: {name_close} ws {} ws {fn_close_tok}\n",
                            param_seq.join(" ws ")
                        ));
                    }
                    func_alts.push(fname);
                }
                ToolConstraint::CustomGrammar { syntax, source } => {
                    constrained_names.push(tool.name.clone());
                    if let Some(alias) = &tool.bare_alias {
                        constrained_names.push(alias.clone());
                    }
                    let param_head = format!(
                        "{param_open_tok} {}",
                        serde_json::to_string(" name=\"input\">").unwrap()
                    );
                    let pname = format!("xml_param_{t_idx}_0");
                    let cc_sub = format!("xml_cc_{t_idx}");
                    let gc = if syntax == "lark" {
                        build_custom_lark_with_close_subgrammar(
                            cc_sub.clone(),
                            source,
                            cdata_close,
                            &["]]>"],
                        )?
                    } else {
                        build_custom_regex_with_close_subgrammar(
                            cc_sub.clone(),
                            source,
                            cdata_close,
                            &["]]>"],
                        )?
                    };
                    subgrammars.push(gc);
                    if source.len() <= MAX_GRAMMAR_BYTES / 4 {
                        let cp_sub = format!("xml_cp_{t_idx}");
                        let gp = if syntax == "lark" {
                            build_custom_lark_with_close_subgrammar(
                                cp_sub.clone(),
                                source,
                                plain_close,
                                &["<", "&"],
                            )?
                        } else {
                            build_custom_regex_with_close_subgrammar(
                                cp_sub.clone(),
                                source,
                                plain_close,
                                &["<", "&"],
                            )?
                        };
                        subgrammars.push(gp);
                        rules.push_str(&format!(
                            "{pname}: {param_head} (@{cp_sub} | \"<![CDATA[\" @{cc_sub}{cdata_tail})\n"
                        ));
                    } else {
                        rules.push_str(&format!(
                            "{pname}: {param_head} \"<![CDATA[\" @{cc_sub}{cdata_tail}\n"
                        ));
                    }
                    let fname = format!("xml_fn_{t_idx}");
                    rules.push_str(&format!("{fname}: {name_close} ws {pname} ws {fn_close_tok}\n"));
                    func_alts.push(fname);
                }
                ToolConstraint::Free => {
                    func_alts.push(format!("({name_close} @xml_free_params {fn_close_tok})"));
                }
            }
        }

        if plan.tools.iter().any(|t| t.constraint.is_free()) || plan.allow_undeclared {
            let plain_val = match param_close_id {
                Some(id) => format!(
                    "XML_FREE_PLAIN: /[^<]+/\nxml_free_plain: XML_FREE_PLAIN? <[{id}]>\n"
                ),
                None => "xml_free_plain[suffix=\"</param>\"]: /[^<]*/\n".to_owned(),
            };
            let cdata_val = match param_close_id {
                Some(id) => format!(
                    "XML_FREE_CDATA: (/(?s:.*)/ & ~(/(?s:.*)/ \"]]>\" /(?s:.*)/))\n\
                     xml_free_cdata_inner[suffix=\"]]>\"]: XML_FREE_CDATA\n\
                     xml_free_cdata: \"<![CDATA[\" xml_free_cdata_inner <[{id}]>\n"
                ),
                None => String::from(
                    "XML_FREE_CDATA: (/(?s:.*)/ & ~(/(?s:.*)/ \"]]>\" /(?s:.*)/))\n\
                     xml_free_cdata_inner[suffix=\"]]></param>\"]: XML_FREE_CDATA\n\
                     xml_free_cdata: \"<![CDATA[\" xml_free_cdata_inner\n",
                ),
            };
            let mut fg = GrammarWithLexer::from_lark(format!(
                "ws: /[ \\t\\r\\n]*/\n\
                 XML_FREE_KEY: /[^\"<>\\r\\n]+/\n\
                 {plain_val}\
                 {cdata_val}\
                 xml_free_param: {param_open_tok} \" name=\\\"\" XML_FREE_KEY \"\\\">\" (xml_free_plain | xml_free_cdata)\n\
                 start: (ws xml_free_param)* ws\n"
            ));
            fg.name = Some("xml_free_params".into());
            subgrammars.push(fg);
        }

        if plan.allow_undeclared {
            let excl = constrained_names
                .iter()
                .map(|n| serde_json::to_string(&format!("{n}\">")).unwrap())
                .collect::<Vec<_>>()
                .join(" | ");
            let other = if excl.is_empty() {
                "OTHER: /[^\"<>\\s\\r\\n]+\">/\n".to_owned()
            } else {
                format!("OTHER: (/[^\"<>\\s\\r\\n]+\">/ & ~({excl}))\n")
            };
            let mut og = GrammarWithLexer::from_lark(format!("{other}start: OTHER\n"));
            og.name = Some("xml_other_name".into());
            subgrammars.push(og);
            func_alts.push(format!("(@xml_other_name @xml_free_params {fn_close_tok})"));
        }

        if func_alts.is_empty() {
            return Err(grammar_err(
                "strict tool grammar requires at least one active tool",
            ));
        }

        rules.push_str(&format!(
            "xml_fn_after_name: {}\n\
             tool_after_open: \" name=\\\"\" xml_fn_after_name\n\
             tool: {fn_open_tok} tool_after_open\n",
            func_alts.join(" | ")
        ));
        let tail_tools = if plan.single_call { "" } else { " (ws tool)*" };
        rules.push_str(&format!("tools: tool{tail_tools}\n"));

        let body_branches = if has_structured_answer {
            if plan.require_call {
                "tools".to_owned()
            } else {
                "(@answer | tools)".to_owned()
            }
        } else if plan.require_call {
            "tools".to_owned()
        } else {
            let pre_call = match fn_open_id {
                Some(_) => {
                    let mut pg = GrammarWithLexer::from_lark(
                        "PRE: (/(?s:.+)/ & ~(/(?s:.*)/ /<function[ \\t\\r\\n]*name[ \\t\\r\\n]*=/ /(?s:.*)/))\n\
                         start: PRE\n"
                            .to_owned(),
                    );
                    pg.name = Some("xml_pre_call".into());
                    subgrammars.push(pg);
                    "@xml_pre_call tools | tools".to_owned()
                }
                None => {
                    let mut pg = GrammarWithLexer::from_lark(
                        "PRE: (/(?s:.*)/ & ~(/(?s:.*)/ /<function[ \\t\\r\\n]*name[ \\t\\r\\n]*=/ /(?s:.*)/))\n\
                         start[suffix=\"<function name=\\\"\"]: PRE\n"
                            .to_owned(),
                    );
                    pg.name = Some("xml_pre_call".into());
                    subgrammars.push(pg);
                    format!("@xml_pre_call xml_fn_after_name{tail_tools} | tools")
                }
            };
            rules.push_str(&format!("xml_tools_from_prose: {pre_call}\n"));
            "(@plain_answer | xml_tools_from_prose)".to_owned()
        };

        if envelope.tool_body_start {
            rules.push_str(&format!("start: tool_after_open{tail_tools} ws\n"));
        } else if let Some(end) = envelope.reasoning_end.as_deref() {
            if envelope.tool_ends_reasoning {
                let xml_reasoning_region = |name: &str, close: &str| -> String {
                    let mut forbidden = Vec::new();
                    if self.token_id(end).is_none() {
                        forbidden.push(serde_json::to_string(end).unwrap());
                    }
                    if fn_open_id.is_none() {
                        forbidden.push(serde_json::to_string("<function").unwrap());
                    } else {
                        // `ThinkReasoning` and `TaggedOutput` match `<function` on decoded text
                        // without token-ID gating, so ordinary-byte `<function name=...` inside
                        // reasoning must stay forbidden even when `<function` is a special token.
                        forbidden.push("/<function[ \\t\\r\\n]*name[ \\t\\r\\n]*=/".to_owned());
                    }
                    let text = format!(
                        "(/(?s:.*)/ & ~(/(?s:.*)/ ({}) /(?s:.*)/))",
                        forbidden.join(" | ")
                    );
                    let excluded: Vec<u32> = [end, "<function"]
                        .into_iter()
                        .filter_map(|e| self.token_id(e))
                        .collect();
                    let specials: Vec<String> = self
                        .special_tokens
                        .iter()
                        .filter(|(id, _)| !excluded.contains(id) && !self.eos_ids.contains(id))
                        .map(|(id, _)| id.to_string())
                        .collect();
                    let terminal = format!("{}_TEXT", name.to_uppercase());
                    let ending = if let Some(id) = self.token_id(close) {
                        format!("{name}_end: {terminal} <[{id}]>\n")
                    } else {
                        format!(
                            "{name}_end[suffix={}]: {terminal}\n",
                            serde_json::to_string(close).unwrap()
                        )
                    };
                    let prefix = if specials.is_empty() {
                        String::new()
                    } else {
                        format!("({terminal} <[{}]>)* ", specials.join(","))
                    };
                    format!("{terminal}: {text}\n{ending}{name}: {prefix}{name}_end\n")
                };
                let mut rd = GrammarWithLexer::from_lark(format!(
                    "{}start: reasoning_done\n",
                    xml_reasoning_region("reasoning_done", end)
                ));
                rd.name = Some("xml_rdone".into());
                subgrammars.push(rd);
                let mut rt = GrammarWithLexer::from_lark(format!(
                    "{}start: reasoning_tool\n",
                    xml_reasoning_region("reasoning_tool", "<function")
                ));
                rt.name = Some("xml_rtool".into());
                subgrammars.push(rt);
                rules.push_str(&format!(
                    "start: (@xml_rdone ws {body_branches} | @xml_rtool tool_after_open{tail_tools}) ws\n"
                ));
            } else {
                let mut rg = GrammarWithLexer::from_lark(format!(
                    "{}start: reasoning\n",
                    self.region("reasoning", end)
                ));
                rg.name = Some("xml_reasoning".into());
                subgrammars.push(rg);
                rules.push_str(&format!("start: @xml_reasoning ws {body_branches} ws\n"));
            }
        } else {
            rules.push_str(&format!("start: ws {body_branches} ws\n"));
        }
        self.finish_composed(rules, subgrammars)
    }

    fn delimited_plain_answer_rule(&self, delimited: &super::DelimitedArgsEnvelope) -> String {
        let mut excluded = Vec::new();
        for marker in [
            Some(delimited.call_open.as_str()),
            Some(delimited.args_marker.as_str()),
            delimited.call_id_marker.as_deref(),
            delimited.reasoning_open.as_deref(),
            delimited.reasoning_close.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            if let Some(id) = self.token_id(marker) {
                excluded.push(id);
            }
        }
        let specials: Vec<String> = self
            .special_tokens
            .iter()
            .filter(|(id, _)| !excluded.contains(id) && !self.eos_ids.contains(id))
            .map(|(id, _)| id.to_string())
            .collect();
        if specials.is_empty() {
            "answer: /(?s:.*)/\n".to_owned()
        } else {
            format!("answer: (/(?s:.+)/ | <[{}]>)*\n", specials.join(","))
        }
    }

    pub(crate) fn compile_no_tools(
        &self,
        envelope: Option<&OutputEnvelope>,
        syntax: Option<(ToolParserKind, usize, String)>,
        dsml_token: Option<(u32, String)>,
    ) -> Result<RequestGrammar> {
        let Some((kind, _, _)) = syntax else {
            return Err(grammar_err(
                "no-tool wire grammar requires a prepared model tool parser",
            ));
        };
        let Some(envelope) = envelope else {
            return Err(grammar_err(
                "no-tool wire grammar requires a parsed output envelope",
            ));
        };
        if envelope.tool_body_start {
            return Err(grammar_err(
                "no-tool wire grammar cannot continue an already-opened tool body",
            ));
        }
        match kind {
            ToolParserKind::DelimitedArgsJson => self.compile_no_tools_delimited_args(envelope),
            ToolParserKind::Dsml => self.compile_no_tools_dsml(envelope, dsml_token.as_ref()),
            ToolParserKind::QwenCoder => self.compile_no_tools_qwen(envelope),
            ToolParserKind::GlmArgumentTags => self.compile_no_tools_glm(envelope),
            ToolParserKind::HyArgumentTags => self.compile_no_tools_hy_argument_tags(envelope),
            other => Err(grammar_err(format!(
                "no-tool wire grammar is not supported for {other:?} tool syntax"
            ))),
        }
    }

    fn compile_no_tools_delimited_args(
        &self,
        envelope: &OutputEnvelope,
    ) -> Result<RequestGrammar> {
        use crate::output::tagged::OutputStart;
        let delimited = envelope
            .delimited_args
            .as_ref()
            .ok_or_else(|| grammar_err("missing delimited-args output envelope"))?;
        let reasoning = delimited
            .reasoning_open
            .as_deref()
            .zip(delimited.reasoning_close.as_deref());
        let mut rules = String::from("ws: /[ \\t\\r\\n]*/\n");
        if let Some((open, close)) = reasoning {
            rules.push_str(&self.delimited_region(
                "thinking_body",
                close,
                &[close, delimited.call_open.as_str()],
            ));
            rules.push_str(&format!(
                "thinking: {} thinking_body\n",
                self.marker(open)
            ));
        }
        rules.push_str(&self.delimited_plain_answer_rule(delimited));
        match delimited.start {
            OutputStart::Reasoning => {
                if reasoning.is_none() {
                    return Err(grammar_err(
                        "reasoning output start requires reasoning syntax",
                    ));
                }
                rules.push_str("start: thinking_body answer\n");
            }
            OutputStart::Content => {
                if reasoning.is_some() {
                    rules.push_str("start: (ws thinking)? answer\n");
                } else {
                    rules.push_str("start: answer\n");
                }
            }
            _ => {
                return Err(grammar_err(
                    "no-tool wire grammar cannot continue this delimited-args output state",
                ));
            }
        }
        self.finish_composed(rules, Vec::new())
    }

    fn compile_no_tools_dsml(
        &self,
        envelope: &OutputEnvelope,
        dsml_token: Option<&(u32, String)>,
    ) -> Result<RequestGrammar> {
        let (dsml_id, dsml_str) = dsml_token.ok_or_else(|| {
            grammar_err("DeepSeek DSML no-tool grammar requires the DSML token")
        })?;
        let mut rules = String::from("ws: /[ \\t\\r\\n]*/\n");
        let mut subgrammars = Vec::new();
        push_plain_answer_subgrammar(self, &mut subgrammars, &[dsml_str.as_str()], &[*dsml_id]);
        if let Some(end) = envelope.reasoning_end.as_deref() {
            let mut r_lark = self.region("reasoning", end);
            r_lark.push_str("start: reasoning\n");
            let mut rg = GrammarWithLexer::from_lark(r_lark);
            rg.name = Some("dsml_reasoning".into());
            subgrammars.push(rg);
            rules.push_str("start: @dsml_reasoning ws @plain_answer ws\n");
        } else {
            rules.push_str("start: ws @plain_answer ws\n");
        }
        self.finish_composed(rules, subgrammars)
    }

    fn push_qwen_mention_lexemes(
        &self,
        rules: &mut String,
        include_param_open: bool,
    ) -> (String, String, String, String) {
        let q_pre = Self::proper_lt_prefixes(&["<tool_call>", "<function=", "</tool_call>"]);
        let q_non_marker_lt =
            Self::non_marker_lt_regex(&["tool_call>", "function=", "/tool_call>"], r"\s");
        let q_fn_direct_lt = Self::non_marker_lt_regex(
            &["tool_call>", "function=", "/tool_call>", "/function>"],
            r"p\s",
        );
        let q_tc_pre = q_pre.clone();
        let q_fn_pre = Self::proper_lt_prefixes(&[
            "<parameter=",
            "</function>",
            "<tool_call>",
            "<function=",
            "</tool_call>",
        ]);
        rules.push_str(&format!(
            "QWEN_MENTION_HEADER: /[^<>]*>/\n\
             QWEN_MENTION_SPACE: /[^<>]*>[ \\t\\r\\n]+/\n\
             QWEN_MENTION_TEXT: /[^<>]*>[ \\t\\r\\n]*[^<\\s]/\n\
             QWEN_NONCALL_FUNCTION_LT: /(?:{q_fn_direct_lt}|{q_fn_pre}{q_pre}*{q_non_marker_lt})/\n\
             QWEN_FN_TO_TC: /(?:<tool_call>|{q_fn_pre}{q_pre}*<tool_call>)/\n\
             QWEN_FN_TO_FN: /(?:<function=|{q_fn_pre}{q_pre}*<function=)/\n\
             QWEN_FN_TO_CLOSE: /(?:<\\/tool_call>|{q_fn_pre}{q_pre}*<\\/tool_call>)/\n\
             QWEN_NONCALL_TOOL_LT: /(?:{q_non_marker_lt}|{q_tc_pre}{q_pre}*{q_non_marker_lt})/\n\
             QWEN_TC_TO_TC: /(?:<tool_call>|{q_tc_pre}{q_pre}*<tool_call>)/\n\
             QWEN_TC_TO_FN: /{q_tc_pre}{q_pre}*<function=/\n\
             QWEN_TC_TO_CLOSE: /(?:<\\/tool_call>|{q_tc_pre}{q_pre}*<\\/tool_call>)/\n\
             QWEN_CLOSE_TO_FN: /(?:<function=|{q_pre}*<function=)/\n"
        ));
        if include_param_open {
            rules.push_str("QWEN_PARAMETER_OPEN: /<[ \\t\\r\\n]*parameter[ \\t\\r\\n]*=[ \\t\\r\\n]*/\n");
        }
        rules.push_str(
            "QWEN_MARKUP: (/<[^<>]*>/ & ~(/<\\s*parameter\\s*=\\s*[^<>]*>/) & ~(/<\\/function>/) & ~(/<\\/tool_call>/) & ~(/<function=[^<>]*>/) & ~(/<tool_call>/))\n",
        );
        // A text lexeme cannot end in a special token, so a transition into a special-token
        // delimiter is a rule that ends at that token.
        let mut transition = |terminal: &str, prefix: &str, marker: &str| {
            let Some(id) = self.token_id(marker) else {
                return terminal.to_owned();
            };
            let rule = terminal.to_ascii_lowercase();
            rules.push_str(&format!("{rule}: <[{id}]> | /{prefix}{q_pre}*/ <[{id}]>\n"));
            rule
        };
        let fn_to_tc = transition("QWEN_FN_TO_TC", &q_fn_pre, "<tool_call>");
        let fn_to_close = transition("QWEN_FN_TO_CLOSE", &q_fn_pre, "</tool_call>");
        let tc_to_tc = transition("QWEN_TC_TO_TC", &q_tc_pre, "<tool_call>");
        let tc_to_close = transition("QWEN_TC_TO_CLOSE", &q_tc_pre, "</tool_call>");
        (fn_to_tc, fn_to_close, tc_to_tc, tc_to_close)
    }

    fn push_qwen_pre_subgrammars(&self, subgrammars: &mut Vec<GrammarWithLexer>) {
        // Prose up to and including one marker. Prose cannot contain a special
        // token, so a special-token marker follows the prose as that token.
        for (name, marker) in [
            ("qwen_pre_tc", "<tool_call>"),
            ("qwen_pre_fn", "<function="),
            ("qwen_pre_close", "</tool_call>"),
        ] {
            let end = match self.token_id(marker) {
                Some(id) => format!("start: PRE <[{id}]>\n"),
                None => format!(
                    "start[suffix={}]: PRE\n",
                    serde_json::to_string(marker).unwrap()
                ),
            };
            let mut g = GrammarWithLexer::from_lark(format!(
                "PRE: (/(?s:.*)/ & ~(/(?s:.*)/ (\"<tool_call>\" | \"</tool_call>\" | \"<function=\") /(?s:.*)/))\n{end}"
            ));
            g.name = Some(name.into());
            subgrammars.push(g);
        }
    }

    fn glm_mention_step(
        immed_pre_tc: &str,
        bad_pre_tc: &str,
        tc_open_rule: &str,
        same_tc: &str,
        rest: &str,
    ) -> String {
        format!(
            "ws \">\" {rest} \
             | ws GLM_IMMED_LT {rest} \
             | ws {immed_pre_tc} {same_tc} \
             | ws {tc_open_rule} {same_tc} \
             | ws glm_any_name \">\" {rest} \
             | ws glm_any_name GLM_BAD_LT {rest} \
             | ws glm_any_name {bad_pre_tc} {same_tc} \
             | ws glm_any_name {tc_open_rule} {same_tc} \
             | ws glm_any_name GLM_WS1 \">\" {rest} \
             | ws glm_any_name GLM_WS1 GLM_PROSE_CHAR {rest} \
             | ws glm_any_name GLM_WS1 GLM_BAD_LT {rest} \
             | ws glm_any_name GLM_WS1 {bad_pre_tc} {same_tc} \
             | ws glm_any_name GLM_WS1 {tc_open_rule} {same_tc}"
        )
    }

    fn push_glm_mention_prelude(
        &self,
        rules: &mut String,
        subgrammars: &mut Vec<GrammarWithLexer>,
        any_name_rhs: &str,
        tc_open_id: Option<u32>,
        tc_open_rule: &str,
    ) -> (String, String) {
        let immed_pre = Self::proper_lt_prefixes(&["<tool_call>"]);
        let bad_pre = Self::proper_lt_prefixes(&["<arg_key>", "</tool_call>", "<tool_call>"]);
        let non_tc_lt = Self::non_marker_lt_regex(&["tool_call>"], "");
        let non_call_lt =
            Self::non_marker_lt_regex(&["arg_key>", "/tool_call>", "tool_call>"], "");
        rules.push_str(&format!(
            "glm_any_name: {any_name_rhs}\n\
             GLM_PROSE_CHAR: /[^<>\\s]/\n\
             GLM_IMMED_LT: /{immed_pre}*{non_tc_lt}/\n\
             GLM_IMMED_PRE_TC: /{immed_pre}+<tool_call>/\n\
             GLM_BAD_LT: /(?:{non_call_lt}|{bad_pre}{immed_pre}*{non_tc_lt})/\n\
             GLM_BAD_PRE_TC: /{bad_pre}{immed_pre}*<tool_call>/\n"
        ));
        let (immed_pre_tc, bad_pre_tc) = match tc_open_id {
            Some(id) => {
                rules.push_str(&format!(
                    "glm_immed_pre_tc: /{immed_pre}+/ <[{id}]>\n\
                     glm_bad_pre_tc: /{bad_pre}{immed_pre}*/ <[{id}]>\n"
                ));
                ("glm_immed_pre_tc".to_owned(), "glm_bad_pre_tc".to_owned())
            }
            None => ("GLM_IMMED_PRE_TC".to_owned(), "GLM_BAD_PRE_TC".to_owned()),
        };
        let glm_pre_tc_end = match tc_open_id {
            Some(id) => format!("start: PRE <[{id}]>\n"),
            None => "start[suffix=\"<tool_call>\"]: PRE\n".to_owned(),
        };
        let mut pg = GrammarWithLexer::from_lark(format!(
            "PRE: (/(?s:.*)/ & ~(/(?s:.*)/ \"<tool_call>\" /(?s:.*)/))\n{glm_pre_tc_end}"
        ));
        pg.name = Some("glm_pre_tc".into());
        subgrammars.push(pg);
        let after_mention = Self::glm_mention_step(
            &immed_pre_tc,
            &bad_pre_tc,
            tc_open_rule,
            "glm_after_mention",
            "glm_after",
        );
        rules.push_str(&format!(
            "glm_after: @plain_answer | @glm_pre_tc glm_after_mention\n\
             glm_after_mention: {after_mention}\n"
        ));
        (immed_pre_tc, bad_pre_tc)
    }

    fn compile_no_tools_qwen(&self, envelope: &OutputEnvelope) -> Result<RequestGrammar> {
        let mut rules = String::from("ws: /[ \\t\\r\\n]*/\n");
        let (fn_to_tc, fn_to_close, tc_to_tc, tc_to_close) =
            self.push_qwen_mention_lexemes(&mut rules, false);
        let mut subgrammars = Vec::new();
        push_tagged_answer(
            &mut subgrammars,
            r"(?:<tool_call>|<\/tool_call>|<function=)",
        );
        self.push_qwen_pre_subgrammars(&mut subgrammars);
        rules.push_str(&format!(
            "qwen_after: @plain_answer | @qwen_pre_tc qwen_after_tc | @qwen_pre_fn qwen_after_fn | @qwen_pre_close qwen_after_close\n\
             qwen_after_tc: ws /[^<\\s]/ qwen_after | ws QWEN_NONCALL_TOOL_LT qwen_after | ws {tc_to_tc} qwen_after_tc | ws QWEN_TC_TO_FN qwen_after_fn | ws {tc_to_close} qwen_after_close\n\
             qwen_after_fn: QWEN_MENTION_TEXT qwen_after | QWEN_MENTION_HEADER QWEN_MARKUP qwen_after | QWEN_MENTION_SPACE QWEN_MARKUP qwen_after | QWEN_MENTION_HEADER QWEN_NONCALL_FUNCTION_LT qwen_after | QWEN_MENTION_SPACE QWEN_NONCALL_FUNCTION_LT qwen_after | QWEN_MENTION_HEADER {fn_to_tc} qwen_after_tc | QWEN_MENTION_SPACE {fn_to_tc} qwen_after_tc | QWEN_MENTION_HEADER QWEN_FN_TO_FN qwen_after_fn | QWEN_MENTION_SPACE QWEN_FN_TO_FN qwen_after_fn | QWEN_MENTION_HEADER {fn_to_close} qwen_after_close | QWEN_MENTION_SPACE {fn_to_close} qwen_after_close | \">\"\n\
             qwen_after_close: ws /[^<\\s]/ qwen_after | ws QWEN_NONCALL_TOOL_LT qwen_after | ws {tc_to_tc} qwen_after_tc | ws QWEN_CLOSE_TO_FN qwen_after_fn | ws {tc_to_close} qwen_after_close | /[ \\t\\r\\n]*/\n"
        ));
        if let Some(end) = envelope.reasoning_end.as_deref() {
            let body = if envelope.tool_ends_reasoning {
                self.delimited_region("reasoning", end, &[end, "<tool_call>"])
            } else {
                self.region("reasoning", end)
            };
            let mut rg = GrammarWithLexer::from_lark(format!("{body}start: reasoning\n"));
            rg.name = Some("qwen_reasoning".into());
            subgrammars.push(rg);
            rules.push_str("start: @qwen_reasoning ws qwen_after ws\n");
        } else {
            rules.push_str("start: ws qwen_after ws\n");
        }
        self.finish_composed(rules, subgrammars)
    }

    fn compile_no_tools_glm(&self, envelope: &OutputEnvelope) -> Result<RequestGrammar> {
        let mut rules = String::from("GLM_WS1: /\\s+/\nws: GLM_WS1?\n");
        let mut subgrammars = Vec::new();
        push_tagged_answer(&mut subgrammars, r"<tool_call>");
        let tc_open_id = self.token_id("<tool_call>");
        let tc_open_rule = self.marker("<tool_call>");
        rules.push_str("GLM_UNDECLARED_NAME: /[^<>\\s]+/\n");
        let _ = self.push_glm_mention_prelude(
            &mut rules,
            &mut subgrammars,
            "GLM_UNDECLARED_NAME",
            tc_open_id,
            &tc_open_rule,
        );
        if let Some(end) = envelope.reasoning_end.as_deref() {
            let body = if envelope.tool_ends_reasoning {
                self.delimited_region("reasoning", end, &[end, "<tool_call>"])
            } else {
                self.region("reasoning", end)
            };
            let mut rg = GrammarWithLexer::from_lark(format!("{body}start: reasoning\n"));
            rg.name = Some("glm_reasoning".into());
            subgrammars.push(rg);
            rules.push_str("start: @glm_reasoning ws glm_after ws\n");
        } else {
            rules.push_str("start: ws glm_after ws\n");
        }
        self.finish_composed(rules, subgrammars)
    }

    fn hy_reasoning_region(&self, name: &str, end: &str, close: &str) -> String {
        let mut forbidden = Vec::new();
        if self.token_id(end).is_none() {
            forbidden.push(serde_json::to_string(end).unwrap());
        }
        // `ThinkReasoning` matches `tool_open` (`<tool_calls:opensource>`) on
        // decoded text without token-ID gating, so ordinary-byte
        // `<tool_calls:opensource>` inside reasoning must stay forbidden even when
        // `<tool_calls:opensource>` is a special token.
        forbidden.push(serde_json::to_string("<tool_calls:opensource>").unwrap());
        let text = format!(
            "(/(?s:.*)/ & ~(/(?s:.*)/ ({}) /(?s:.*)/))",
            forbidden.join(" | ")
        );
        let excluded: Vec<u32> = [end, "<tool_calls:opensource>"]
            .into_iter()
            .filter_map(|e| self.token_id(e))
            .collect();
        let specials: Vec<String> = self
            .special_tokens
            .iter()
            .filter(|(id, _)| !excluded.contains(id) && !self.eos_ids.contains(id))
            .map(|(id, _)| id.to_string())
            .collect();
        let terminal = format!("{}_TEXT", name.to_uppercase());
        let ending = if let Some(id) = self.token_id(close) {
            format!("{name}_end: {terminal} <[{id}]>\n")
        } else {
            format!(
                "{name}_end[suffix={}]: {terminal}\n",
                serde_json::to_string(close).unwrap()
            )
        };
        let prefix = if specials.is_empty() {
            String::new()
        } else {
            format!("({terminal} <[{}]>)* ", specials.join(","))
        };
        format!("{terminal}: {text}\n{ending}{name}: {prefix}{name}_end\n")
    }

    fn compile_no_tools_hy_argument_tags(&self, envelope: &OutputEnvelope) -> Result<RequestGrammar> {
        let mut rules = String::from("HY_WS1: /\\s+/\nws: HY_WS1?\n");
        let mut subgrammars = Vec::new();
        push_tagged_answer(
            &mut subgrammars,
            r"(?:<tool_calls:opensource>|<tool_call:opensource>)",
        );
        if let Some(end) = envelope.reasoning_end.as_deref() {
            let body = if envelope.tool_ends_reasoning {
                self.hy_reasoning_region("reasoning", end, end)
            } else {
                self.region("reasoning", end)
            };
            let mut rg = GrammarWithLexer::from_lark(format!("{body}start: reasoning\n"));
            rg.name = Some("hy_reasoning".into());
            subgrammars.push(rg);
            rules.push_str("start: @hy_reasoning ws @plain_answer ws\n");
        } else {
            rules.push_str("start: ws @plain_answer ws\n");
        }
        self.finish_composed(rules, subgrammars)
    }

    fn finish_composed(
        &self,
        rules: String,
        mut subgrammars: Vec<GrammarWithLexer>,
    ) -> Result<RequestGrammar> {
        let mut total_bytes = rules.len();
        for g in &subgrammars {
            total_bytes = total_bytes.saturating_add(
                serde_json::to_string(g)
                    .map(|s| s.len())
                    .unwrap_or(MAX_GRAMMAR_BYTES + 1),
            );
        }
        if total_bytes > MAX_GRAMMAR_BYTES {
            return Err(grammar_err(format!(
                "composed strict tool grammar exceeds {MAX_GRAMMAR_BYTES} bytes"
            )));
        }
        let mut grammars = Vec::with_capacity(1 + subgrammars.len());
        grammars.push(GrammarWithLexer::from_lark(rules));
        grammars.append(&mut subgrammars);
        let top = TopLevelGrammar {
            grammars,
            max_tokens: None,
        };
        self.compile(top)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        grammar::tests::{
            byte_tokenizer, byte_tokenizer_with, byte_tokenizer_with_special, decimal_schema,
        },
        model::contract::{ReasoningParser, ReasoningParserKind, ToolParser, ToolParserKind},
        output::{
            Event, Input, OutputConfig, OutputPipeline, Termination,
            tagged::{OutputConfig as TaggedConfig, OutputStart},
            tml::CONTROL_MARKERS,
        },
    };
    use serde_json::json;

    fn accepts_bytes(
        compiler: &GrammarCompiler,
        env: &OutputEnvelope,
        plan: &ToolGrammarPlan,
        text: &str,
        eos: u32,
    ) -> bool {
        let mut g = compiler
            .compile_with_strict_tools(None, Some(env), plan)
            .unwrap();
        for &b in text.as_bytes() {
            if g.advance(u32::from(b)).is_err() {
                return false;
            }
        }
        g.advance(eos).is_ok()
    }

    #[test]
    fn strict_schema_admission_accepts_closed_subset_and_rejects_open_or_unsupported() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let valid = [
            json!({"type": "object", "additionalProperties": false}),
            json!({
                "type": "object",
                "properties": {
                    "city": {"type": "string", "minLength": 2, "maxLength": 20, "pattern": "^[A-Za-z ]+$"},
                    "units": {"enum": ["c", "f"]},
                    "days": {"type": "integer", "minimum": 1, "maximum": 7},
                    "ratio": {"type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0, "multipleOf": 0.25},
                    "note": {"type": ["string", "null"]},
                    "pair": {"type": "array", "prefixItems": [{"type": "string"}, {"type": "integer"}], "items": false, "minItems": 2, "maxItems": 2},
                    "child": {"$ref": "#/$defs/Node"}
                },
                "required": ["city", "units", "days", "ratio", "note", "pair", "child"],
                "additionalProperties": false,
                "$defs": {
                    "Node": {
                        "type": "object",
                        "properties": {
                            "label": {"const": "leaf"},
                            "next": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]}
                        },
                        "required": ["label", "next"],
                        "additionalProperties": false
                    }
                }
            }),
        ];
        for s in &valid {
            validate_strict_tool_schema(&compiler, "weather", s).unwrap();
        }

        let invalid = [
            json!({"type": "object"}),
            json!({"type": "object", "additionalProperties": true}),
            json!({"type": "object", "properties": {"a": {"type": "string"}}, "additionalProperties": false}),
            json!({"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a", "b"], "additionalProperties": false}),
            json!({"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a", "a"], "additionalProperties": false}),
            json!({"type": "object", "properties": {"nested": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}, "required": ["nested"], "additionalProperties": false}),
            json!({"type": "object", "oneOf": [{"type": "object", "additionalProperties": false}], "additionalProperties": false}),
            json!({"type": "object", "allOf": [{"type": "object", "additionalProperties": false}], "additionalProperties": false}),
            json!({"type": "object", "not": {"type": "null"}, "additionalProperties": false}),
            json!({"type": "object", "patternProperties": {"^a": {"type": "string"}}, "additionalProperties": false}),
            json!({"type": "object", "minProperties": 1, "additionalProperties": false}),
            json!({"type": "object", "properties": {"xs": {"type": "array", "items": {"type": "integer"}, "uniqueItems": true}}, "required": ["xs"], "additionalProperties": false}),
            json!({"type": "object", "properties": {"x": {"$ref": "https://example.com/s.json"}}, "required": ["x"], "additionalProperties": false}),
            json!({"type": "object", "properties": {"x": {"$ref": "#/$defs/Loop"}}, "required": ["x"], "additionalProperties": false, "$defs": {"Loop": {"$ref": "#/$defs/Loop"}}}),
            json!({"type": "object", "properties": {"s": {"type": "string", "pattern": "[unclosed"}}, "required": ["s"], "additionalProperties": false}),
            json!({"type": "object", "properties": {"n": {"type": "number", "multipleOf": 0.0}}, "required": ["n"], "additionalProperties": false}),
            json!({"type": "object", "properties": {"n": {"type": "integer", "minimum": 5, "maximum": 1}}, "required": ["n"], "additionalProperties": false}),
        ];
        for s in &invalid {
            assert!(
                validate_strict_tool_schema(&compiler, "bad", s).is_err(),
                "expected strict rejection for {s}"
            );
        }
    }

    #[test]
    fn qwen_and_glm_strict_grammars_constrain_calls_and_parse_cleanly() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let schema = json!({
            "type": "object",
            "properties": {
                "city": {"type": "string", "minLength": 2, "pattern": r"^(Asia\/Tokyo|Berlin)$"},
                "days": {"type": "integer"},
                "filter": {"anyOf":[{"$ref":"#/$defs/filter"},{"type":"null"}]}
            },
            "$defs":{"filter":{"type":"object","properties":{"hourly":{"type":["boolean","string"]}},"required":["hourly"],"additionalProperties":false}},
            "required": ["city", "days", "filter"],
            "additionalProperties": false
        });

        // QwenCoder compact (wrapping_newlines = 0) and newline-wrapped (wrapping_newlines = 1)
        for wrapping in [0usize, 1usize] {
            let mut syntax = crate::model::testing::metadata().frontend;
            syntax.reasoning = None;
            syntax.tools = Some(ToolParser {
                kind: ToolParserKind::QwenCoder,
                wrapping_newlines: wrapping as u32,
                tag_separator: String::new(),
                open: String::new(),
                close: String::new(),
                args_marker: String::new(),
                call_id_marker: String::new(),
            });
            let mut out_cfg = OutputConfig {
                syntax,
                control_tokens: vec![],
                content: TaggedConfig {
                    structured: false,
                    start: OutputStart::Content,
                    tools: vec![
                        json!({"type":"function","function":{"name":"weather","parameters":schema}}),
                    ],
                },
                structured_allows_tools: false,
            };
            let env = OutputPipeline::grammar_envelope(&out_cfg).unwrap();
            let plan = ToolGrammarPlan {
                tools: vec![StrictToolSpec {
                    name: "weather".into(),
                    bare_alias: None,
                    constraint: ToolConstraint::StrictSchema(&schema),
                }],
                syntax: Some((ToolParserKind::QwenCoder, wrapping, String::new())),
                dsml_token: None,
                allow_undeclared: true,
                require_call: false,
                single_call: true,
            };
            compiler
                .compile_presented_strict_tools(None, Some(&env), &plan, Some(&mut out_cfg.content))
                .unwrap();
            let nl = if wrapping > 0 { "\n" } else { "" };
            let good_call = format!(
                "<tool_call><function=weather><parameter=city>{nl}Asia/Tokyo{nl}</parameter><parameter=days>{nl}3{nl}</parameter><parameter=filter>{nl}{{\"hourly\":true}}{nl}</parameter></function></tool_call>"
            );
            assert!(accepts_bytes(
                &compiler,
                &env,
                &plan,
                "Plain prose without tools.",
                256
            ));
            assert_tag_mention(&compiler, &env, &plan, out_cfg.clone());
            let bare = format!(
                "Checking. <function=weather><parameter=city>{nl}Asia/Tokyo{nl}</parameter><parameter=days>{nl}3{nl}</parameter><parameter=filter>{nl}{{\"hourly\":true}}{nl}</parameter></function>"
            );
            assert!(accepts_bytes(&compiler, &env, &plan, &bare, 256));
            assert_eq!(decoded_args(out_cfg.clone(), &bare)["city"], "Asia/Tokyo");
            assert!(accepts_bytes(&compiler, &env, &plan, &good_call, 256));
            assert!(!accepts_bytes(
                &compiler,
                &env,
                &plan,
                &format!("{good_call}\n{good_call}"),
                256
            ));
            assert!(!accepts_bytes(
                &compiler,
                &env,
                &plan,
                &format!("{good_call} and then {good_call}"),
                256
            ));
            let wrong_type = good_call.replace(
                &format!("<parameter=days>{nl}3{nl}"),
                &format!("<parameter=days>{nl}\"three\"{nl}"),
            );
            assert!(!accepts_bytes(&compiler, &env, &plan, &wrong_type, 256));
            for malformed_boundary in [
                good_call.replace(
                    &format!("<parameter=city>{nl}Asia/Tokyo{nl}</parameter>"),
                    &format!("<parameter=city>{nl}Asia</ parameter>Tokyo{nl}</parameter>"),
                ),
                good_call.replace(
                    &format!("<parameter=city>{nl}Asia/Tokyo{nl}</parameter>"),
                    &format!("<parameter=city>{nl}Asia< parameter =extra>Tokyo{nl}</parameter>"),
                ),
            ] {
                assert!(
                    !accepts_bytes(&compiler, &env, &plan, &malformed_boundary, 256),
                    "{malformed_boundary}"
                );
            }

            let nested = good_call.replace(
                "\"hourly\":true",
                "\"hourly\":\"literal </parameter></function></tool_call>\"",
            );
            assert!(accepts_bytes(&compiler, &env, &plan, &nested, 256));
            assert_eq!(
                decoded_args(out_cfg.clone(), &nested)["filter"]["hourly"],
                "literal </parameter></function></tool_call>"
            );
            let mut relaxed = out_cfg.clone();
            relaxed.content.tools[0]["function"]["strict"] = Value::Bool(false);
            let malformed = good_call.replace("{\"hourly\":true}", "{\"hourly\":\"unfinished");
            assert_eq!(
                decoded_args(relaxed, &malformed)["filter"],
                "{\"hourly\":\"unfinished"
            );
            let mut pipe = OutputPipeline::new(out_cfg);
            let mut evs = pipe.push(Input::Text(&good_call)).unwrap();
            evs.extend(pipe.finish(Termination::Eos).unwrap());
            let validator = validate_strict_tool_schema(&compiler, "weather", &schema).unwrap();
            let args: String = evs
                .iter()
                .filter_map(|e| match e {
                    Event::ToolArguments { text, .. } => Some(text.as_str()),
                    _ => None,
                })
                .collect();
            validator.validate(&args).unwrap();
        }

        // GlmArgumentTags with required tool_choice
        let mut glm_syntax = crate::model::testing::metadata().frontend;
        glm_syntax.reasoning = None;
        glm_syntax.tools = Some(ToolParser {
            kind: ToolParserKind::GlmArgumentTags,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        let mut glm_cfg = OutputConfig {
            syntax: glm_syntax,
            control_tokens: vec![],
            content: TaggedConfig {
                structured: false,
                start: OutputStart::Content,
                tools: vec![
                    json!({"type":"function","function":{"name":"weather","parameters":schema}}),
                ],
            },
            structured_allows_tools: false,
        };
        let glm_env = OutputPipeline::grammar_envelope(&glm_cfg).unwrap();
        let glm_plan = ToolGrammarPlan {
            tools: vec![StrictToolSpec {
                name: "weather".into(),
                bare_alias: None,
                constraint: ToolConstraint::StrictSchema(&schema),
            }],
            syntax: Some((ToolParserKind::GlmArgumentTags, 0, String::new())),
            dsml_token: None,
            allow_undeclared: false,
            require_call: true,
            single_call: true,
        };
        compiler
            .compile_presented_strict_tools(
                None,
                Some(&glm_env),
                &glm_plan,
                Some(&mut glm_cfg.content),
            )
            .unwrap();
        let glm_good = "<tool_call>weather<arg_key>city</arg_key><arg_value>Berlin</arg_value><arg_key>days</arg_key><arg_value>5</arg_value><arg_key>filter</arg_key><arg_value>{\"hourly\":false}</arg_value></tool_call>";
        assert!(!accepts_bytes(
            &compiler,
            &glm_env,
            &glm_plan,
            "No tool call",
            256
        ));
        assert!(accepts_bytes(&compiler, &glm_env, &glm_plan, glm_good, 256));
        let nested = glm_good.replace(
            "\"hourly\":false",
            "\"hourly\":\"literal </arg_value></tool_call>\"",
        );
        assert!(accepts_bytes(&compiler, &glm_env, &glm_plan, &nested, 256));
        let glm_auto = ToolGrammarPlan {
            tools: vec![StrictToolSpec {
                name: "weather".into(),
                bare_alias: None,
                constraint: ToolConstraint::StrictSchema(&schema),
            }],
            require_call: false,
            allow_undeclared: true,
            ..glm_plan
        };
        assert_tag_mention(&compiler, &glm_env, &glm_auto, glm_cfg.clone());
        let mut relaxed = glm_cfg.clone();
        relaxed.content.tools[0]["function"]["strict"] = Value::Bool(false);
        let malformed = glm_good.replace("{\"hourly\":false}", "{\"hourly\":\"unfinished");
        assert_eq!(
            decoded_args(relaxed, &malformed)["filter"],
            "{\"hourly\":\"unfinished"
        );
        assert_eq!(
            decoded_args(glm_cfg, &nested)["filter"]["hourly"],
            "literal </arg_value></tool_call>"
        );
    }

    fn assert_tag_mention(
        c: &GrammarCompiler,
        env: &OutputEnvelope,
        plan: &ToolGrammarPlan,
        cfg: OutputConfig,
    ) {
        let text = "Use `<tool_call>` to mark a call.";
        assert!(accepts_bytes(c, env, plan, text, 256));
        let mut pipe = OutputPipeline::new(cfg);
        let mut events = pipe.push(Input::Text(text)).unwrap();
        events.extend(pipe.finish(Termination::Eos).unwrap());
        let mut content = String::new();
        for e in events {
            match e {
                Event::Content(s) => content.push_str(&s),
                other => panic!("unexpected {other:?}"),
            }
        }
        assert_eq!(content, text);
    }

    fn decoded_args(cfg: OutputConfig, wire: &str) -> Value {
        let mut parser = OutputPipeline::new(cfg);
        let mut args = String::new();
        for part in wire.as_bytes().chunks(1) {
            for event in parser
                .push(Input::Text(std::str::from_utf8(part).unwrap()))
                .unwrap()
            {
                if let Event::ToolArguments { text, .. } = event {
                    args.push_str(&text);
                }
            }
        }
        for event in parser.finish(Termination::Eos).unwrap() {
            if let Event::ToolArguments { text, .. } = event {
                args.push_str(&text);
            }
        }
        serde_json::from_str(&args).unwrap()
    }

    #[test]
    fn tml_json_strict_grammar_rebases_root_ref_and_parses_end_to_end() {
        let tokenizer = byte_tokenizer_with(&CONTROL_MARKERS);
        let controls: Vec<_> = CONTROL_MARKERS
            .iter()
            .map(|m| (tokenizer.token_to_id(m).unwrap(), (*m).to_owned()))
            .collect();
        let compiler = GrammarCompiler::new(&tokenizer, 320, &[256, 257], &controls).unwrap();
        let schema = json!({
            "type": "object",
            "properties": {
                "label": {"type": "string"},
                "child": {"anyOf": [{"$ref": "#"}, {"type": "null"}]}
            },
            "required": ["label", "child"],
            "additionalProperties": false
        });
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.tools = Some(ToolParser {
            kind: ToolParserKind::TmlJson,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        syntax.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::ContentHeaders,
            open: "<|content_thinking|>".into(),
            close: "<|end_message|>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec![],
        });
        let out_cfg = OutputConfig {
            syntax,
            control_tokens: controls.clone(),
            content: TaggedConfig {
                structured: false,
                start: OutputStart::RecipientHeader,
                tools: vec![
                    json!({"type":"function","function":{"name":"tree","parameters":schema}}),
                ],
            },
            structured_allows_tools: false,
        };
        let env = OutputPipeline::grammar_envelope(&out_cfg).unwrap();
        let plan = ToolGrammarPlan {
            tools: vec![StrictToolSpec {
                name: "tree".into(),
                bare_alias: None,
                constraint: ToolConstraint::StrictSchema(&schema),
            }],
            syntax: Some((ToolParserKind::TmlJson, 0, String::new())),
            dsml_token: None,
            allow_undeclared: false,
            require_call: true,
            single_call: true,
        };
        let invoke_id = tokenizer
            .token_to_id("<|content_invoke_tool_json|>")
            .unwrap();
        let end_id = tokenizer.token_to_id("<|end_message|>").unwrap();

        let advance_tml = |payload: &str| -> bool {
            let mut rg = compiler
                .compile_with_strict_tools(None, Some(&env), &plan)
                .unwrap();
            for &b in b"tree" {
                if rg.advance(u32::from(b)).is_err() {
                    return false;
                }
            }
            if rg.advance(invoke_id).is_err() {
                return false;
            }
            for &b in payload.as_bytes() {
                if rg.advance(u32::from(b)).is_err() {
                    return false;
                }
            }
            rg.advance(end_id).is_ok() && rg.advance(256).is_ok()
        };

        let payload =
            r#"{"name":"tree","args":{"label":"root","child":{"label":"leaf","child":null}}}"#;
        assert!(advance_tml(payload));
        let mut parser = OutputPipeline::new(out_cfg);
        let mut events = parser.push(Input::Text("tree")).unwrap();
        for (id, marker, body) in [
            (invoke_id, "<|content_invoke_tool_json|>", payload),
            (end_id, "<|end_message|>", ""),
        ] {
            events.extend(parser.push(Input::Token(id)).unwrap());
            events.extend(parser.push(Input::Text(marker)).unwrap());
            if !body.is_empty() {
                events.extend(parser.push(Input::Text(body)).unwrap());
            }
        }
        events.extend(parser.finish(Termination::Eos).unwrap());
        let [
            Event::ToolBegin { name, .. },
            Event::ToolArguments { text, .. },
            Event::ToolEnd { .. },
        ] = events.as_slice()
        else {
            panic!("{events:?}")
        };
        assert_eq!(name, "tree");
        assert_eq!(
            serde_json::from_str::<Value>(text).unwrap(),
            json!({"label":"root","child":{"label":"leaf","child":null}})
        );
        validate_strict_tool_schema(&compiler, "tree", &schema)
            .unwrap()
            .validate(text)
            .unwrap();
        assert!(!advance_tml(
            r#"{"name":"tree","args":{"label":"root","extra":1,"child":null}}"#
        ));
        let auto = ToolGrammarPlan {
            require_call: false,
            allow_undeclared: true,
            ..plan
        };
        let mut unknown = compiler
            .compile_with_strict_tools(None, Some(&env), &auto)
            .unwrap();
        assert!(
            !b"unknown"
                .iter()
                .all(|b| unknown.advance((*b).into()).is_ok())
                || unknown.advance(invoke_id).is_err()
        );
    }

    #[test]
    fn unsupported_dialects_reject_strict_tools_explicitly() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let env = OutputEnvelope {
            delimited_args: None,
            recipient: None,
            reasoning_end: None,
            tool: Some(("<tool>".into(), "</tool>".into())),
            function: None,
            tool_ends_reasoning: false,
            response: None,
            message_close: None,
            tool_body_start: false,
        };
        let schema = json!({"type":"object","additionalProperties":false});
        for kind in [
            ToolParserKind::Xtml,
            ToolParserKind::MiniMaxXml,
            ToolParserKind::GemmaCall,
            ToolParserKind::Atem,
            ToolParserKind::TaggedJson,
        ] {
            let plan = ToolGrammarPlan {
                tools: vec![StrictToolSpec {
                    name: "f".into(),
                    bare_alias: None,
                    constraint: ToolConstraint::StrictSchema(&schema),
                }],
                syntax: Some((kind, 0, String::new())),
                dsml_token: None,
                allow_undeclared: false,
                require_call: false,
                single_call: false,
            };
            assert!(
                compiler
                    .compile_with_strict_tools(None, Some(&env), &plan)
                    .is_err(),
                "expected rejection for {kind:?}"
            );
        }
    }

    #[test]
    fn strict_literal_assertions_cannot_silently_drop_a_pattern() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let schema = json!({"type":"object","additionalProperties":false,"required":["color"],
            "properties":{"color":{"type":"string","enum":["red","blue"],"pattern":"^r"}}});
        assert!(validate_strict_tool_schema(&compiler, "paint", &schema).is_err());
    }

    #[test]
    fn embedded_tool_payload_keeps_reference_namespaces_and_aliases() {
        let schema = json!({"type":"object","additionalProperties":false,"required":["a","b"],
            "properties":{"a":{"$ref":"#/$defs/alias"},"b":{"$ref":"#/definitions/__strict_root__"}},
            "$defs":{"alias":{"$ref":"#/$defs/x~1y~0z"},"x/y~z":{"const":"hello"},"__strict_root__":{"const":9}},
            "definitions":{"__strict_root__":{"const":17}}});
        let SplitBranches::Pure {
            string_branch: Some(a),
            ..
        } = split_top_property(&schema, &schema["properties"]["a"])
        else {
            panic!("string alias lost")
        };
        assert_eq!(a["const"], "hello");
        let wrapper = embed_schema_in_tml_wrapper("f", &schema);
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        for (n, valid) in [(17, true), (9, false)] {
            let mut g = compiler.compile_json_schema(&wrapper).unwrap();
            let body = format!(r#"{{"name":"f","args":{{"a":"hello","b":{n}}}}}"#);
            let accepted =
                body.bytes().all(|b| g.advance(b.into()).is_ok()) && g.advance(256).is_ok();
            assert_eq!(accepted, valid, "{body}");
        }
    }

    #[test]
    fn strict_bounds_do_not_round_integers_or_fractional_multiples() {
        let schema = json!({"type":"object","additionalProperties":false,"required":["n","step"],
            "properties":{"n":{"type":"integer","maximum":9007199254740992u64},"step":{"type":"number","multipleOf":0.1}}});
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let exact = r#"{"n":9007199254740992,"step":0.3}"#;
        let rounded = r#"{"n":9007199254740993,"step":0.3}"#;
        let fractional = r#"{"n":1,"step":1e-12}"#;
        let grammar = validate_strict_tool_schema(&compiler, "measure", &schema).unwrap();
        grammar.validate(exact).unwrap();
        assert!(grammar.validate(rounded).is_err());
        assert!(grammar.validate(fractional).is_err());

        let schema = json!({"type":"object","properties":{"big":{"type":"integer","minimum":1}},
            "required":["big"],"additionalProperties":false});
        let grammar = validate_strict_tool_schema(&compiler, "measure", &schema).unwrap();
        grammar
            .validate(r#"{"big": 123456789012345678901234567890}"#)
            .unwrap();
        assert!(grammar.validate(r#"{"big": 0}"#).is_err());

        for maximum in [1_000_000_000_000_000_000u64, i64::MAX as u64] {
            let schema = json!({"type":"object","additionalProperties":false,
                "required":["n"],
                "properties":{"n":{"type":"integer","maximum":maximum}}});
            let grammar = validate_strict_tool_schema(&compiler, "measure", &schema).unwrap();
            grammar.validate(&json!({"n": maximum}).to_string()).unwrap();
            assert!(grammar.validate(&json!({"n": maximum + 1}).to_string()).is_err());
        }

        // Bounds that binary64 conversion, integer adjustment, or llguidance
        // cannot enforce at their exact decimal value must fail admission with
        // AdmissionError::Grammar (HTTP 400).
        let min_rounded = json!({"type":"object","additionalProperties":false,
            "required":["n"],
            "properties":{"n":{"type":"integer","minimum":9_007_199_254_740_993u64}}});
        let err = validate_strict_tool_schema(&compiler, "measure", &min_rounded)
            .err()
            .expect("integer minimum 2^53 + 1 must fail admission");
        assert!(
            matches!(err, Error::Admission(AdmissionError::Grammar(_))),
            "{err}"
        );

        let excl_min_boundary = json!({"type":"object","additionalProperties":false,
            "required":["n"],
            "properties":{"n":{"type":"integer","exclusiveMinimum":9_007_199_254_740_992u64}}});
        let err = validate_strict_tool_schema(&compiler, "measure", &excl_min_boundary)
            .err()
            .expect("integer exclusiveMinimum 2^53 must fail admission");
        assert!(
            matches!(err, Error::Admission(AdmissionError::Grammar(_))),
            "{err}"
        );

        let max_rounded = json!({"type":"object","additionalProperties":false,
            "required":["n"],
            "properties":{"n":{"type":"integer","maximum":9_007_199_254_740_993u64}}});
        let err = validate_strict_tool_schema(&compiler, "measure", &max_rounded)
            .err()
            .expect("integer maximum 2^53 + 1 must fail admission");
        assert!(
            matches!(err, Error::Admission(AdmissionError::Grammar(_))),
            "{err}"
        );

        let raw_frac_rounded = r#"{"type":"object","additionalProperties":false,"required":["x"],
            "properties":{"x":{"type":"number","minimum":0.30000000000000001}}}"#;
        let frac_rounded: Value = serde_json::from_str(raw_frac_rounded).unwrap();
        let err = validate_strict_tool_schema_with_raw(
            &compiler,
            "measure",
            &frac_rounded,
            Some(raw_frac_rounded),
        )
        .err()
        .expect("number minimum 0.30000000000000001 must fail admission");
        assert!(
            matches!(err, Error::Admission(AdmissionError::Grammar(_))),
            "{err}"
        );

        let rejected_int_min = json!({"type":"object","additionalProperties":false,
            "required":["n"],
            "properties":{"n":{"type":"integer","minimum":i64::MIN}}});
        let err = validate_strict_tool_schema(&compiler, "measure", &rejected_int_min)
            .err()
            .expect("integer minimum -2^63 should fail admission");
        assert!(matches!(err, Error::Admission(AdmissionError::Grammar(_))), "{err}");

        let rejected_num_min = json!({"type":"object","additionalProperties":false,
            "required":["x"],
            "properties":{"x":{"type":"number","minimum":1_152_921_504_606_846_976u64}}});
        let err = validate_strict_tool_schema(&compiler, "measure", &rejected_num_min)
            .err()
            .expect("number minimum 2^60 should fail admission");
        assert!(matches!(err, Error::Admission(AdmissionError::Grammar(_))), "{err}");
    }

    #[test]
    fn strict_exact_decimal_bounds_both_signs_adjustments_and_nested_schemas() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();

        let validate_raw = |raw: &str| {
            let val: Value = serde_json::from_str(raw).unwrap();
            validate_strict_tool_schema_with_raw(&compiler, "measure", &val, Some(raw))
        };

        // 1. Admitted exact integer bounds of both signs: verify both sides of every boundary.
        for (raw, valid, invalid) in [
            (
                r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","minimum":9007199254740992}}}"#,
                r#"{"n":9007199254740992}"#,
                r#"{"n":9007199254740991}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","minimum":-9007199254740992}}}"#,
                r#"{"n":-9007199254740992}"#,
                r#"{"n":-9007199254740993}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","minimum":-1000000000000000000}}}"#,
                r#"{"n":-1000000000000000000}"#,
                r#"{"n":-1000000000000000001}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","exclusiveMinimum":9007199254740991}}}"#,
                r#"{"n":9007199254740992}"#,
                r#"{"n":9007199254740991}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","exclusiveMinimum":-9007199254740992}}}"#,
                r#"{"n":-9007199254740991}"#,
                r#"{"n":-9007199254740992}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","exclusiveMaximum":9007199254740992}}}"#,
                r#"{"n":9007199254740991}"#,
                r#"{"n":9007199254740992}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","exclusiveMaximum":-9007199254740991}}}"#,
                r#"{"n":-9007199254740992}"#,
                r#"{"n":-9007199254740991}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","minimum":1.5}}}"#,
                r#"{"n":2}"#,
                r#"{"n":1}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","maximum":-1.5}}}"#,
                r#"{"n":-2}"#,
                r#"{"n":-1}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","exclusiveMinimum":1.5}}}"#,
                r#"{"n":2}"#,
                r#"{"n":1}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","exclusiveMaximum":-1.5}}}"#,
                r#"{"n":-2}"#,
                r#"{"n":-1}"#,
            ),
        ] {
            let g = validate_raw(raw)
                .unwrap_or_else(|e| panic!("expected exact integer bound to admit ({raw}): {e}"));
            g.validate(valid)
                .unwrap_or_else(|e| panic!("expected {valid} valid for {raw}: {e}"));
            assert!(
                g.validate(invalid).is_err(),
                "expected {invalid} invalid for {raw}"
            );
        }

        // 2. Rejected integer bounds of both signs (rounding, adjustment, saturation, i64::MIN).
        for raw in [
            r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","minimum":9007199254740993}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","maximum":9007199254740993}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","minimum":-9007199254740993}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","maximum":-9007199254740993}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","exclusiveMinimum":9007199254740992}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","exclusiveMaximum":-9007199254740992}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","maximum":9223372036854775806}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","maximum":9223372036854775808}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","minimum":-9223372036854775807}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","minimum":-9223372036854775808}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","maximum":-9223372036854775808}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","minimum":9007199254740992.5}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","maximum":-9007199254740992.5}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","minimum":1.00000000000000001}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","maximum":-1.00000000000000001}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","exclusiveMaximum":1.00000000000000001}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","exclusiveMinimum":-1.00000000000000001}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","minimum":1.00000000000000001,"maximum":1.00000000000000002}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["n"],"properties":{"n":{"type":"integer","minimum":1e-325}}}"#,
        ] {
            let err = validate_raw(raw).err().unwrap_or_else(|| {
                panic!("expected unrepresentable integer bound to fail admission: {raw}")
            });
            assert!(
                matches!(err, Error::Admission(AdmissionError::Grammar(_))),
                "{raw}: {err}"
            );
        }

        // 3. Admitted exact number bounds of both signs (including equivalent decimal
        // spellings, sign-asymmetric ranges, large fractional bounds, and neighbor
        // classes adjacent to the rejected llguidance sub-unit shapes).
        for (raw, valid, invalid) in [
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":0.30}}}"#,
                r#"{"x":0.3}"#,
                r#"{"x":0.29999999999999999}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":3e-1}}}"#,
                r#"{"x":0.3}"#,
                r#"{"x":0.29999999999999999}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","maximum":-3e-1}}}"#,
                r#"{"x":-0.3}"#,
                r#"{"x":-0.29999999999999999}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":0.30000000000000004}}}"#,
                r#"{"x":0.30000000000000004}"#,
                r#"{"x":0.3}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","maximum":-0.30000000000000004}}}"#,
                r#"{"x":-0.30000000000000004}"#,
                r#"{"x":-0.3}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","exclusiveMinimum":9007199254740992}}}"#,
                r#"{"x":9007199254740992.1}"#,
                r#"{"x":9007199254740992}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","exclusiveMaximum":-9007199254740992}}}"#,
                r#"{"x":-9007199254740992.1}"#,
                r#"{"x":-9007199254740992}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","exclusiveMinimum":-1,"maximum":-0.5}}}"#,
                r#"{"x":-0.999}"#,
                r#"{"x":-1}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":-1,"exclusiveMaximum":0}}}"#,
                r#"{"x":-0.001}"#,
                r#"{"x":-0}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","exclusiveMinimum":0}}}"#,
                r#"{"x":0.001}"#,
                r#"{"x":0}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","exclusiveMinimum":0,"maximum":1.5}}}"#,
                r#"{"x":0.001}"#,
                r#"{"x":0}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":-1.5,"exclusiveMaximum":0}}}"#,
                r#"{"x":-0.001}"#,
                r#"{"x":0}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":-5.5,"maximum":-0.5}}}"#,
                r#"{"x":-5.5}"#,
                r#"{"x":-5.5001}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","maximum":1000000000000000.5}}}"#,
                r#"{"x":1000000000000000.5}"#,
                r#"{"x":1000000000000000.6}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":100000000000000.1}}}"#,
                r#"{"x":100000000000000.1}"#,
                r#"{"x":100000000000000.0}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":0,"maximum":0.5}}}"#,
                r#"{"x":0.5}"#,
                r#"{"x":0.9}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":1,"maximum":1.5}}}"#,
                r#"{"x":1.5}"#,
                r#"{"x":1.9}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":-1.5,"maximum":-1}}}"#,
                r#"{"x":-1.5}"#,
                r#"{"x":-1.9}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","maximum":0.25}}}"#,
                r#"{"x":0.20}"#,
                r#"{"x":0.26}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":0.5,"maximum":0.55}}}"#,
                r#"{"x":0.50}"#,
                r#"{"x":0.56}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","exclusiveMaximum":0}}}"#,
                r#"{"x":-0.001}"#,
                r#"{"x":0}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","exclusiveMaximum":0}}}"#,
                r#"{"x":-0.001}"#,
                r#"{"x":-0}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","exclusiveMinimum":1,"maximum":2.5}}}"#,
                r#"{"x":1.001}"#,
                r#"{"x":1}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":-2.5,"exclusiveMaximum":-1}}}"#,
                r#"{"x":-1.001}"#,
                r#"{"x":-1}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":0.0,"maximum":-0.0}}}"#,
                r#"{"x":0}"#,
                r#"{"x":0.1}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":-0.0}}}"#,
                r#"{"x":0}"#,
                r#"{"x":-0.1}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","exclusiveMinimum":0,"maximum":1}}}"#,
                r#"{"x":0.001}"#,
                r#"{"x":0.0}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","exclusiveMinimum":0,"exclusiveMaximum":1}}}"#,
                r#"{"x":0.5}"#,
                r#"{"x":1.0}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","exclusiveMinimum":1,"exclusiveMaximum":2}}}"#,
                r#"{"x":1.5}"#,
                r#"{"x":1.0}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","exclusiveMinimum":-1,"exclusiveMaximum":0}}}"#,
                r#"{"x":-0.5}"#,
                r#"{"x":-0.0}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":0.5,"exclusiveMaximum":1}}}"#,
                r#"{"x":0.99}"#,
                r#"{"x":1.0}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","exclusiveMinimum":0}}}"#,
                r#"{"x":0.001}"#,
                r#"{"x":0.0}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","exclusiveMinimum":1}}}"#,
                r#"{"x":1.001}"#,
                r#"{"x":1.0}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","exclusiveMaximum":-1}}}"#,
                r#"{"x":-1.001}"#,
                r#"{"x":-1.0}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":0,"exclusiveMaximum":0.5}}}"#,
                r#"{"x":0.49}"#,
                r#"{"x":0.50}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","exclusiveMinimum":0.25}}}"#,
                r#"{"x":0.251}"#,
                r#"{"x":0.250}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","maximum":-0.0}}}"#,
                r#"{"x":0}"#,
                r#"{"x":0.1}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":-0.5,"maximum":-0.0}}}"#,
                r#"{"x":0}"#,
                r#"{"x":0.1}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":-0.0,"maximum":0.5}}}"#,
                r#"{"x":0}"#,
                r#"{"x":-0.1}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","exclusiveMinimum":-0.5,"maximum":0.5}}}"#,
                r#"{"x":0}"#,
                r#"{"x":-0.5}"#,
            ),
        ] {
            let g = validate_raw(raw)
                .unwrap_or_else(|e| panic!("expected exact number bound to admit ({raw}): {e}"));
            g.validate(valid)
                .unwrap_or_else(|e| panic!("expected {valid} valid for {raw}: {e}"));
            assert!(
                g.validate(invalid).is_err(),
                "expected {invalid} invalid for {raw}"
            );
        }

        // 4. Rejected number bounds (binary64 precision loss, large bounds, and llguidance boundary bugs).
        for raw in [
            r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":0.30000000000000001}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","maximum":0.30000000000000001}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","exclusiveMinimum":-0.30000000000000001}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","exclusiveMaximum":-0.30000000000000001}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":1.00000000000000001}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","maximum":-1.00000000000000001}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":9007199254740993}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","maximum":-9007199254740993}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":9007199254740992.5}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","maximum":-9007199254740992.5}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":100000000000000000001}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","exclusiveMinimum":0,"maximum":0.5}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","exclusiveMinimum":1,"maximum":1.5}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":-1.5,"exclusiveMaximum":-1}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":-0.5,"exclusiveMaximum":0}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":-0.0,"maximum":0.0}}}"#,
        ] {
            let err = validate_raw(raw).err().unwrap_or_else(|| {
                panic!("expected unrepresentable number bound to fail admission: {raw}")
            });
            assert!(
                matches!(err, Error::Admission(AdmissionError::Grammar(_))),
                "{raw}: {err}"
            );
        }

        // 5. Nested schemas ($defs/$ref incl. JSON-pointer escapes, definitions/$ref,
        // anyOf, items, prefixItems, union types, escaped keys, and last-key-wins duplicates).
        for raw in [
            r##"{"type":"object","additionalProperties":false,"required":["x"],"$defs":{"Amt":{"type":"number","minimum":0.30000000000000001}},"properties":{"x":{"$ref":"#/$defs/Amt"}}}"##,
            r##"{"type":"object","additionalProperties":false,"required":["x"],"$defs":{"a~b/c":{"type":"number","minimum":0.30000000000000001}},"properties":{"x":{"$ref":"#/$defs/a~0b~1c"}}}"##,
            r##"{"type":"object","additionalProperties":false,"required":["x"],"definitions":{"Amt":{"type":"number","maximum":-0.30000000000000001}},"properties":{"x":{"$ref":"#/definitions/Amt"}}}"##,
            r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"anyOf":[{"type":"null"},{"type":"number","minimum":0.30000000000000001}]}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"array","items":{"type":"number","minimum":0.30000000000000001}}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"array","prefixItems":[{"type":"integer","minimum":1.00000000000000001}],"items":false}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":["number","null"],"minimum":0.30000000000000001}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":["integer","number"],"minimum":0.30000000000000001}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","\u006dinimum":0.30000000000000001}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":0.3,"minimum":0.30000000000000001}}}"#,
        ] {
            let err = validate_raw(raw).err().unwrap_or_else(|| {
                panic!("expected nested unrepresentable bound to fail admission: {raw}")
            });
            assert!(
                matches!(err, Error::Admission(AdmissionError::Grammar(_))),
                "{raw}: {err}"
            );
        }

        // Multi-type unions where exact and compiled integer intervals agree the
        // integer branch is empty must stay satisfiable via their other branch,
        // while an integer-only schema or a rounding-corrupted empty interval fails.
        for (raw, valid, invalid) in [
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":["integer","number"],"exclusiveMinimum":0,"exclusiveMaximum":1}}}"#,
                r#"{"x":0.5}"#,
                r#"{"x":1}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":["integer","null"],"exclusiveMinimum":0,"exclusiveMaximum":1}}}"#,
                r#"{"x":null}"#,
                r#"{"x":0}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":["integer","null"],"minimum":0.25,"maximum":0.75}}}"#,
                r#"{"x":null}"#,
                r#"{"x":0}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"anyOf":[{"type":"integer","minimum":0.25,"maximum":0.75},{"type":"null"}]}}}"#,
                r#"{"x":null}"#,
                r#"{"x":1}"#,
            ),
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"anyOf":[{"type":"number","minimum":5,"maximum":3},{"type":"null"}]}}}"#,
                r#"{"x":null}"#,
                r#"{"x":4}"#,
            ),
        ] {
            let g = validate_raw(raw).unwrap_or_else(|e| {
                panic!("expected satisfiable union schema to admit ({raw}): {e}")
            });
            g.validate(valid).unwrap();
            assert!(g.validate(invalid).is_err());
        }
        for raw in [
            r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"integer","exclusiveMinimum":0,"exclusiveMaximum":1}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"integer","minimum":0.25,"maximum":0.75}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":["integer","null"],"minimum":1.00000000000000001,"maximum":1.00000000000000002}}}"#,
            r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":["integer","null"],"minimum":18014398509481984,"exclusiveMaximum":18014398509481985}}}"#,
        ] {
            let err = validate_raw(raw).err().unwrap_or_else(|| {
                panic!("expected empty/rounded integer schema to fail admission: {raw}")
            });
            assert!(
                matches!(err, Error::Admission(AdmissionError::Grammar(_))),
                "{raw}: {err}"
            );
        }

        // Duplicate key where the winning last key is exact must be admitted, and
        // JSON-pointer escaped `$defs` entries with exact bounds must admit cleanly.
        for (raw, valid, invalid) in [
            (
                r#"{"type":"object","additionalProperties":false,"required":["x"],"properties":{"x":{"type":"number","minimum":0.30000000000000001,"minimum":0.3}}}"#,
                r#"{"x":0.3}"#,
                r#"{"x":0.29}"#,
            ),
            (
                r##"{"type":"object","additionalProperties":false,"required":["x"],"$defs":{"a~b/c":{"type":"number","minimum":0.3}},"properties":{"x":{"$ref":"#/$defs/a~0b~1c"}}}"##,
                r#"{"x":0.3}"#,
                r#"{"x":0.29}"#,
            ),
        ] {
            let g = validate_raw(raw).unwrap();
            g.validate(valid).unwrap();
            assert!(g.validate(invalid).is_err());
        }
    }

    #[test]
    fn decimal_answers_and_raw_arguments_enforce_pattern_and_length_together() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let schema = json!({
            "type":"object", "additionalProperties":false, "required":["price"],
            "properties":{"price":{"type":"string", "minLength":2, "maxLength":3,
                "pattern":decimal_schema()["anyOf"][1]["pattern"]}}
        });
        let env = OutputPipeline::grammar_envelope(&qwen_special_config(&schema, 0, false)).unwrap();
        let plan = qwen_special_plan(&schema, 0, false, true);
        let grammar = compiler
            .compile_with_strict_tools(Some(AnswerConstraint::Json(&schema)), Some(&env), &plan)
            .unwrap();
        for (value, valid) in [
            (".5", true),
            ("1.0", true),
            ("+.", false),
            ("a1", false),
            ("1a", false),
            ("1e5", false),
            ("1", false),
            ("1.00", false),
            ("١٢", false),
        ] {
            for text in [
                json!({"price":value}).to_string(),
                format!("<tool_call><function=weather><parameter=price>{value}</parameter></function></tool_call>"),
            ] {
                let mut request = grammar.clone();
                let accepted = text
                    .bytes()
                    .map(u32::from)
                    .chain([256])
                    .all(|token| request.advance(token).is_ok());
                assert_eq!(accepted, valid, "{text}");
            }
        }

        // Without minLength/maxLength, anchored decimal_places raw parameters
        // still reject prefix/suffix junk and excess fractional digits.
        let places_schema = json!({
            "type":"object", "additionalProperties":false, "required":["price"],
            "properties":{"price":{"type":"string",
                "pattern":r"^(?!^[-+.]*$)[+-]?0*\d*\.?\d{0,2}0*$"}}
        });
        let places_env =
            OutputPipeline::grammar_envelope(&qwen_special_config(&places_schema, 0, false)).unwrap();
        let places_plan = qwen_special_plan(&places_schema, 0, false, true);
        let places_grammar = compiler
            .compile_with_strict_tools(None, Some(&places_env), &places_plan)
            .unwrap();
        for (value, valid) in [
            ("1.23", true),
            ("1.2300", true),
            ("1e5", false),
            ("a1.2", false),
            ("1.2a", false),
            ("1.234", false),
        ] {
            let text = format!(
                "<tool_call><function=weather><parameter=price>{value}</parameter></function></tool_call>"
            );
            let mut request = places_grammar.clone();
            let accepted = text
                .bytes()
                .map(u32::from)
                .chain([256])
                .all(|token| request.advance(token).is_ok());
            assert_eq!(accepted, valid, "{text}");
        }
    }

    #[test]
    fn strict_patterns_preserve_anchors_on_each_alternative() {
        let c = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let schema = json!({"type":"object","additionalProperties":false,"required":["v"],"properties":{"v":{"type":"string","pattern":"^a|b$"}}});
        let v = validate_strict_tool_schema(&c, "match", &schema).unwrap();
        for (s, valid) in [("ax", true), ("yb", true), ("xay", false)] {
            assert_eq!(
                v.validate(&json!({"v":s}).to_string()).is_ok(),
                valid,
                "{s}"
            );
        }
    }

    #[test]
    fn rejects_repeated_schema_expansion_before_building_subgrammars() {
        let c = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let schema = json!({"type":"object","properties":{"one":{"$ref":"#/$defs/v"},"two":{"$ref":"#/$defs/v"}},
            "required":["one","two"],"additionalProperties":false,"$defs":{"v":{"type":"integer","description":"x".repeat(MAX_GRAMMAR_BYTES / 2)}}});
        let plan = ToolGrammarPlan {
            tools: vec![StrictToolSpec {
                name: "lookup".into(),
                bare_alias: None,
                constraint: ToolConstraint::StrictSchema(&schema),
            }],
            syntax: Some((ToolParserKind::QwenCoder, 0, String::new())),
            dsml_token: None,
            allow_undeclared: false,
            require_call: true,
            single_call: true,
        };
        let env = OutputEnvelope {
            delimited_args: None,
            recipient: None,
            reasoning_end: None,
            tool: Some(("<tool_call>".into(), "</tool_call>".into())),
            function: None,
            tool_ends_reasoning: false,
            response: None,
            message_close: None,
            tool_body_start: false,
        };
        assert!(
            c.compile_with_strict_tools(None, Some(&env), &plan)
                .err()
                .unwrap()
                .to_string()
                .contains("schema expansion")
        );
        let mut dag = json!({"type":"object","properties":{"x":{"$ref":"#/$defs/r15"}},"required":["x"],"additionalProperties":false,"$defs":{"r0":{"type":"integer"}}});
        for i in 1..=15 {
            let r = json!({"$ref":format!("#/$defs/r{}",i-1)});
            dag["$defs"][format!("r{i}")] = json!({"anyOf":[r,r]});
        }
        let shared = ToolGrammarPlan {
            tools: vec![StrictToolSpec {
                name: "f".into(),
                bare_alias: None,
                constraint: ToolConstraint::StrictSchema(&dag),
            }],
            ..plan
        };
        assert!(
            c.compile_with_strict_tools(None, Some(&env), &shared)
                .err()
                .unwrap()
                .to_string()
                .contains("schema expansion")
        );
    }

    #[test]
    fn tuple_tail_requires_a_schema_or_length_bound() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let mut s = json!({"type":"object","additionalProperties":false,"required":["xs"],"properties":{"xs":{"type":"array","prefixItems":[{"type":"integer"}]}}});
        assert!(validate_strict_tool_schema(&compiler, "f", &s).is_err());
        s["properties"]["xs"]["maxItems"] = json!(1);
        let v = validate_strict_tool_schema(&compiler, "f", &s).unwrap();
        assert!(v.validate(r#"{"xs":[1]}"#).is_ok());
        assert!(v.validate(r#"{"xs":[1,{}]}"#).is_err());
    }

    #[test]
    fn unguarded_reference_cycles_fail_before_compiler_expansion() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        // A is reachable unguarded through the direct branch of anyOf, and guarded through
        // property `b`. Adjacent branches, so branch order cannot change the verdict.
        let guarded = json!({"type":"object","properties":{"b":{"$ref":"#/$defs/B"}},"required":["b"],"additionalProperties":false});
        let unguarded = json!({"$ref":"#/$defs/B"});
        for guarded_first in [false, true] {
            let branches = if guarded_first {
                json!([guarded.clone(), unguarded.clone()])
            } else {
                json!([unguarded.clone(), guarded.clone()])
            };
            let schema = json!({"type":"object","properties":{"a":{"$ref":"#/$defs/A"}},"required":["a"],"additionalProperties":false,
                "$defs":{"A":{"anyOf":branches},"B":{"$ref":"#/$defs/A"}}});
            match validate_strict_tool_schema(&compiler, "f", &schema) {
                Ok(_) => panic!("guarded_first={guarded_first}: unguarded cycle admitted"),
                Err(error) => {
                    let text = error.to_string();
                    assert!(
                        text.contains("cyclic unguarded $ref"),
                        "guarded_first={guarded_first}: wrong rejection: {text}"
                    );
                }
            }
            let plan = ToolGrammarPlan {
                tools: vec![StrictToolSpec {
                    name: "f".into(),
                    bare_alias: None,
                    constraint: ToolConstraint::StrictSchema(&schema),
                }],
                syntax: None,
                dsml_token: None,
                allow_undeclared: false,
                require_call: true,
                single_call: true,
            };
            let direct = compiler
                .compile_with_strict_tools(None, None, &plan)
                .err()
                .expect("direct strict compiler entry admitted an unguarded cycle")
                .to_string();
            assert!(
                direct.contains("cyclic unguarded $ref"),
                "guarded_first={guarded_first}: direct compiler returned {direct}"
            );
        }
        // Control: the same recursion reached only through object properties is admitted,
        // so the rejection above is the cycle walk, not an anyOf shape complaint.
        let guarded_only = json!({"type":"object","properties":{"a":{"$ref":"#/$defs/A"}},"required":["a"],"additionalProperties":false,
            "$defs":{"A":{"anyOf":[guarded.clone()]},"B":{"$ref":"#/$defs/A"}}});
        validate_strict_tool_schema(&compiler, "f", &guarded_only)
            .expect("guarded recursion must be admitted");
    }

    #[test]
    fn qwen_undeclared_name_rule_compiles_without_strict_tools() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.reasoning = None;
        syntax.tools = Some(ToolParser {
            kind: ToolParserKind::QwenCoder,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        let mut out_cfg = OutputConfig {
            syntax,
            control_tokens: vec![],
            content: TaggedConfig {
                structured: false,
                start: OutputStart::Content,
                tools: vec![json!({"type":"function","function":{"name":"free"}})],
            },
            structured_allows_tools: false,
        };
        let env = OutputPipeline::grammar_envelope(&out_cfg).unwrap();
        let plan = ToolGrammarPlan {
            tools: vec![StrictToolSpec {
                name: "free".into(),
                bare_alias: None,
                constraint: ToolConstraint::Free,
            }],
            syntax: Some((ToolParserKind::QwenCoder, 0, String::new())),
            dsml_token: None,
            allow_undeclared: true,
            require_call: false,
            single_call: true,
        };
        compiler
            .compile_presented_strict_tools(None, Some(&env), &plan, Some(&mut out_cfg.content))
            .unwrap();
        assert!(accepts_bytes(
            &compiler,
            &env,
            &plan,
            "<function=free></function>",
            256
        ));
        assert!(accepts_bytes(
            &compiler,
            &env,
            &plan,
            "<function=other><parameter=x>1</parameter></function>",
            256
        ));
        assert!(accepts_bytes(
            &compiler,
            &env,
            &plan,
            "prose <function=free> text",
            256
        ));
    }

    #[test]
    fn strict_large_flat_array_validates() {
        let c = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let schema = json!({"type":"object","properties":{"xs":{"type":"array","items":{"type":"integer"}}},"required":["xs"],"additionalProperties":false});
        let v = validate_strict_tool_schema(&c, "f", &schema).unwrap();
        let xs: Vec<i64> = (0..20_000).collect();
        let arg = json!({"xs": xs}).to_string();
        match v.validate(&arg) {
            Ok(()) => {}
            Err(e) => panic!("{} bytes: {e}", arg.len()),
        }
    }

    #[test]
    fn strict_stacked_references_accept_a_trailing_variant() {
        let c = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let mut defs = serde_json::Map::new();
        defs.insert("a0".into(), json!({"type":"integer"}));
        for i in 1..=24 {
            defs.insert(format!("a{i}"), json!({"$ref":format!("#/$defs/a{}", i-1)}));
        }
        let schema = json!({"type":"object","properties":{"v":{"anyOf":[{"type":"string"},{"$ref":"#/$defs/a24"}]}},"required":["v"],"additionalProperties":false,"$defs":defs});
        let v = validate_strict_tool_schema(&c, "f", &schema).unwrap();
        assert!(v.validate(r#"{"v":7}"#).is_ok());
    }

    #[test]
    fn strict_recursive_union_accepts_a_deep_value() {
        let c = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let schema = json!({"type":"object","properties":{"root":{"$ref":"#/$defs/E"}},"required":["root"],"additionalProperties":false,
        "$defs":{"E":{"anyOf":[
            {"type":"null"},
            {"type":"object","properties":{"payload":{"$ref":"#/$defs/E"},"kind":{"const":"a"}},"required":["payload","kind"],"additionalProperties":false},
            {"type":"object","properties":{"payload":{"$ref":"#/$defs/E"},"kind":{"const":"b"}},"required":["payload","kind"],"additionalProperties":false}
        ]}}});
        let v = validate_strict_tool_schema(&c, "f", &schema).unwrap();
        let mut value = json!(null);
        for _ in 0..10 {
            value = json!({"payload": value, "kind": "b"});
        }
        let arg = json!({"root": value}).to_string();
        match v.validate(&arg) {
            Ok(()) => {}
            Err(e) => panic!("{} bytes: {e}", arg.len()),
        }
    }

    #[test]
    fn strict_array_of_unions_validates() {
        let c = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let schema = json!({"type":"object","properties":{"xs":{"type":"array","items":{"anyOf":[{"$ref":"#/$defs/U"},{"type":"null"}]}}},"required":["xs"],"additionalProperties":false,
            "$defs":{"U":{"anyOf":[{"type":"string"},{"type":"integer"}]}}});
        let v = validate_strict_tool_schema(&c, "f", &schema).unwrap();
        let xs: Vec<Value> = (0..5_000)
            .map(|i| if i % 2 == 0 { json!(i) } else { Value::Null })
            .collect();
        let arg = json!({"xs": xs}).to_string();
        match v.validate(&arg) {
            Ok(()) => {}
            Err(e) => panic!("{} bytes: {e}", arg.len()),
        }
        assert!(v.validate(&json!({"xs":[true]}).to_string()).is_err());
    }

    #[test]
    fn qwen_parallel_calls_allow_prose_between() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let schema = json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false});
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.reasoning = None;
        syntax.tools = Some(ToolParser {
            kind: ToolParserKind::QwenCoder,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        let mut out_cfg = OutputConfig {
            syntax,
            control_tokens: vec![],
            content: TaggedConfig {
                structured: false,
                start: OutputStart::Content,
                tools: vec![
                    json!({"type":"function","function":{"name":"weather","parameters":schema}}),
                ],
            },
            structured_allows_tools: false,
        };
        let env = OutputPipeline::grammar_envelope(&out_cfg).unwrap();
        let plan = ToolGrammarPlan {
            tools: vec![StrictToolSpec {
                name: "weather".into(),
                bare_alias: None,
                constraint: ToolConstraint::StrictSchema(&schema),
            }],
            syntax: Some((ToolParserKind::QwenCoder, 0, String::new())),
            dsml_token: None,
            allow_undeclared: true,
            require_call: false,
            single_call: false,
        };
        compiler
            .compile_presented_strict_tools(None, Some(&env), &plan, Some(&mut out_cfg.content))
            .unwrap();
        let call = "<function=weather><parameter=city>Asia/Tokyo</parameter></function>";
        assert!(accepts_bytes(
            &compiler,
            &env,
            &plan,
            &format!("{call} then {call}"),
            256
        ));
        assert!(!accepts_bytes(
            &compiler,
            &env,
            &plan,
            "<function=weather></function>",
            256
        ));
    }

    fn assert_prose_at_eos(config: &OutputConfig, text: &str) {
        use crate::output::{Event, Input, Termination};
        let mut parser = OutputPipeline::new(config.clone());
        let mut events = parser.push(Input::Text(text)).unwrap();
        events.extend(parser.finish(Termination::Eos).unwrap());
        assert_eq!(events, [Event::Content(text.into())], "{text:?}");
    }

    fn assert_unfinished_at_eos(config: &OutputConfig, text: &str) {
        use crate::output::{Input, Termination};
        let mut parser = OutputPipeline::new(config.clone());
        parser.push(Input::Text(text)).unwrap();
        assert!(parser.finish(Termination::Eos).is_err(), "{text:?}");
    }

    #[test]
    fn qwen_tag_mentions_work_with_wrapped_parameters() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let schema = json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false});
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.reasoning = None;
        syntax.tools = Some(ToolParser {
            kind: ToolParserKind::QwenCoder,
            wrapping_newlines: 1,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        let mut out_cfg = OutputConfig {
            syntax,
            control_tokens: vec![],
            content: TaggedConfig {
                structured: false,
                start: OutputStart::Content,
                tools: vec![
                    json!({"type":"function","function":{"name":"weather","parameters":schema}}),
                ],
            },
            structured_allows_tools: false,
        };
        let env = OutputPipeline::grammar_envelope(&out_cfg).unwrap();
        let plan = ToolGrammarPlan {
            tools: vec![StrictToolSpec {
                name: "weather".into(),
                bare_alias: None,
                constraint: ToolConstraint::StrictSchema(&schema),
            }],
            syntax: Some((ToolParserKind::QwenCoder, 1, String::new())),
            dsml_token: None,
            allow_undeclared: true,
            require_call: false,
            single_call: true,
        };
        compiler
            .compile_presented_strict_tools(None, Some(&env), &plan, Some(&mut out_cfg.content))
            .unwrap();
        for text in [
            "Use <function=weather> to mark a call.",
            "Avoid <tool_call>.",
            "Close with </tool_call>.",
        ] {
            assert!(accepts_bytes(&compiler, &env, &plan, text, 256), "{text}");
            assert_prose_at_eos(&out_cfg, text);
        }
        assert!(!accepts_bytes(
            &compiler,
            &env,
            &plan,
            "Avoid <tool_call>",
            256
        ));
        assert_unfinished_at_eos(&out_cfg, "Avoid <tool_call>");
    }

    #[test]
    fn qwen_string_values_round_trip_tool_markers() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let schema = json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false});
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.reasoning = None;
        syntax.tools = Some(ToolParser {
            kind: ToolParserKind::QwenCoder,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        let mut out_cfg = OutputConfig {
            syntax,
            control_tokens: vec![],
            content: TaggedConfig {
                structured: false,
                start: OutputStart::Content,
                tools: vec![
                    json!({"type":"function","function":{"name":"weather","strict":true,"parameters":schema}}),
                ],
            },
            structured_allows_tools: false,
        };
        let env = OutputPipeline::grammar_envelope(&out_cfg).unwrap();
        let plan = ToolGrammarPlan {
            tools: vec![StrictToolSpec {
                name: "weather".into(),
                bare_alias: None,
                constraint: ToolConstraint::StrictSchema(&schema),
            }],
            syntax: Some((ToolParserKind::QwenCoder, 0, String::new())),
            dsml_token: None,
            allow_undeclared: false,
            require_call: false,
            single_call: true,
        };
        compiler
            .compile_presented_strict_tools(None, Some(&env), &plan, Some(&mut out_cfg.content))
            .unwrap();
        for marker in ["a<function=x>b", "a<tool_call>b"] {
            let wire = format!("<function=weather><parameter=city>{marker}</parameter></function>");
            assert!(
                accepts_bytes(&compiler, &env, &plan, &wire, 256),
                "{marker}"
            );
            assert_eq!(decoded_args(out_cfg.clone(), &wire)["city"], marker);
        }
    }

    /// Qwen4 tokenizers mark these markers special. Bytes 1, 2, and 3 in test text stand for them.
    const QWEN_SPECIAL_MARKERS: [&str; 3] = ["<tool_call>", "</tool_call>", "</think>"];

    fn qwen_special_ids(tokenizer: &tokenizers::Tokenizer, text: &str) -> Vec<u32> {
        text.bytes()
            .map(|byte| match byte {
                1..=3 => tokenizer
                    .token_to_id(QWEN_SPECIAL_MARKERS[usize::from(byte) - 1])
                    .unwrap(),
                byte => u32::from(byte),
            })
            .collect()
    }

    fn qwen_special_config(
        schema: &Value,
        wrapping_newlines: u32,
        reasoning: bool,
    ) -> OutputConfig {
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.reasoning = reasoning.then(|| ReasoningParser {
            kind: ReasoningParserKind::ThinkTags,
            open: "<think>".into(),
            close: "</think>".into(),
            wrapping_newlines,
            terminal_markers: vec!["<tool_call>".into()],
        });
        syntax.tools = Some(ToolParser {
            kind: ToolParserKind::QwenCoder,
            wrapping_newlines,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        OutputConfig {
            syntax,
            control_tokens: vec![],
            content: TaggedConfig {
                structured: false,
                start: if reasoning {
                    OutputStart::Reasoning
                } else {
                    OutputStart::Content
                },
                tools: vec![json!({"type":"function","function":{
                    "name":"weather","strict":true,"parameters":schema
                }})],
            },
            structured_allows_tools: false,
        }
    }

    fn qwen_special_plan(
        schema: &Value,
        wrapping_newlines: u32,
        require_call: bool,
        single_call: bool,
    ) -> ToolGrammarPlan<'_> {
        ToolGrammarPlan {
            tools: vec![StrictToolSpec {
                name: "weather".into(),
                bare_alias: None,
                constraint: ToolConstraint::StrictSchema(schema),
            }],
            syntax: Some((
                ToolParserKind::QwenCoder,
                wrapping_newlines as usize,
                String::new(),
            )),
            dsml_token: None,
            allow_undeclared: !require_call,
            require_call,
            single_call,
        }
    }

    fn qwen_special_call(wrapping_newlines: u32) -> &'static str {
        if wrapping_newlines == 0 {
            "\x01<function=weather><parameter=city>Berlin</parameter></function>\x02"
        } else {
            "\x01\n<function=weather>\n<parameter=city>\nBerlin\n</parameter>\n</function>\n\x02"
        }
    }

    fn qwen_special_accepts(
        compiler: &GrammarCompiler,
        env: &OutputEnvelope,
        plan: &ToolGrammarPlan,
        tokenizer: &tokenizers::Tokenizer,
        text: &str,
    ) -> bool {
        let mut grammar = compiler
            .compile_with_strict_tools(None, Some(env), plan)
            .unwrap();
        qwen_special_ids(tokenizer, text)
            .into_iter()
            .chain([256])
            .all(|id| grammar.advance(id).is_ok())
    }

    fn qwen_special_args(
        tokenizer: &tokenizers::Tokenizer,
        config: OutputConfig,
        text: &str,
    ) -> Value {
        let mut parser = OutputPipeline::new(config);
        let mut events = Vec::new();
        for id in qwen_special_ids(tokenizer, text) {
            events.extend(parser.push(Input::Token(id)).unwrap());
            let decoded = tokenizer.decode(&[id], false).unwrap();
            events.extend(parser.push(Input::Text(&decoded)).unwrap());
        }
        events.extend(parser.finish(Termination::Eos).unwrap());
        let arguments: String = events
            .iter()
            .filter_map(|event| match event {
                Event::ToolArguments { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        serde_json::from_str(&arguments).unwrap()
    }

    #[test]
    fn qwen_special_token_call_delimiters_start_and_close_strict_calls() {
        let tokenizer = byte_tokenizer_with_special(&QWEN_SPECIAL_MARKERS);
        let open = tokenizer.token_to_id("<tool_call>").unwrap();
        let compiler = GrammarCompiler::new(&tokenizer, 320, &[256, 257], &[]).unwrap();
        let schema = json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false});
        for wrapping_newlines in [0, 1] {
            let config = qwen_special_config(&schema, wrapping_newlines, false);
            let env = OutputPipeline::grammar_envelope(&config).unwrap();
            let call = qwen_special_call(wrapping_newlines);
            for (require_call, single_call) in [(false, true), (false, false), (true, true)] {
                let plan = qwen_special_plan(&schema, wrapping_newlines, require_call, single_call);
                let grammar = compiler
                    .compile_with_strict_tools(None, Some(&env), &plan)
                    .unwrap();
                assert_ne!(
                    grammar.mask()[open as usize / 32] & (1 << (open % 32)),
                    0,
                    "{wrapping_newlines} {require_call} {single_call}"
                );
                for (text, accepted) in [
                    (call.to_owned(), true),
                    (format!("Checking. {call}"), true),
                    (format!("{call}\n{call}"), !single_call),
                    (format!("{call}{call}"), !single_call),
                    (format!("{call} Done."), !require_call),
                    (format!("{call}\n{call}\nDone."), !single_call),
                    (
                        format!("{call}\n{}", call.replace('\x01', "<tool_call>")),
                        false,
                    ),
                    (call.replace("</parameter>", ""), false),
                    (
                        call.replace('\x01', "<tool_call>")
                            .replace('\x02', "</tool_call>"),
                        false,
                    ),
                ] {
                    assert_eq!(
                        qwen_special_accepts(&compiler, &env, &plan, &tokenizer, &text),
                        accepted,
                        "{text:?} {wrapping_newlines} {require_call} {single_call}"
                    );
                }
            }
            assert_eq!(
                qwen_special_args(&tokenizer, config, call),
                json!({"city":"Berlin"})
            );
        }
    }

    #[test]
    fn qwen_special_token_call_delimiters_follow_or_end_reasoning() {
        let tokenizer = byte_tokenizer_with_special(&QWEN_SPECIAL_MARKERS);
        let compiler = GrammarCompiler::new(&tokenizer, 320, &[256, 257], &[]).unwrap();
        let schema = json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false});
        for wrapping_newlines in [0, 1] {
            let config = qwen_special_config(&schema, wrapping_newlines, true);
            let env = OutputPipeline::grammar_envelope(&config).unwrap();
            assert!(env.tool_ends_reasoning);
            let call = qwen_special_call(wrapping_newlines);
            for require_call in [false, true] {
                let plan = qwen_special_plan(&schema, wrapping_newlines, require_call, true);
                for (text, accepted) in [
                    (format!("Plan.\x03{call}"), true),
                    (format!("Plan.\x03Checking. {call}"), true),
                    (format!("Plan.{call}"), true),
                    ("Plan.\x03Hello.".to_owned(), !require_call),
                    (
                        format!(
                            "Plan.{}",
                            call.replace('\x01', "<tool_call>")
                                .replace('\x02', "</tool_call>")
                        ),
                        false,
                    ),
                ] {
                    assert_eq!(
                        qwen_special_accepts(&compiler, &env, &plan, &tokenizer, &text),
                        accepted,
                        "{text:?} {wrapping_newlines} {require_call}"
                    );
                }
            }
            assert_eq!(
                qwen_special_args(&tokenizer, config, &format!("Plan.{call}")),
                json!({"city":"Berlin"})
            );
        }
    }

    #[test]
    fn qwen_special_token_delimiters_keep_prose_mentions_and_inline_calls() {
        let tokenizer = byte_tokenizer_with_special(&QWEN_SPECIAL_MARKERS);
        let compiler = GrammarCompiler::new(&tokenizer, 320, &[256, 257], &[]).unwrap();
        let schema = json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false});
        let config = qwen_special_config(&schema, 0, false);
        let env = OutputPipeline::grammar_envelope(&config).unwrap();
        let plan = qwen_special_plan(&schema, 0, false, true);
        let accepts = |text: &str| qwen_special_accepts(&compiler, &env, &plan, &tokenizer, text);
        for text in [
            "Use \x01<3",
            "Use \x01<foo> literally.",
            "Use \x01<tool_<b> literally.",
            "Use \x01<<3 in prose.",
            "Use `\x01` to mark a call.",
            "Close with \x02.",
            "Avoid \x02",
            "Use \x01\x02<b> literally.",
            "Use \x02<b> literally.",
            "Use <function=weather> \x02 literally.",
        ] {
            assert!(accepts(text), "{text:?}");
        }
        for inline_call in [
            "Use `\x01<function=weather><parameter=city>NYC</parameter></function>\x02` to call.",
            "Use \x01<\x01<function=weather><parameter=city>NYC</parameter></function>\x02",
            "Use <function=weather>\x01<function=weather><parameter=city>NYC</parameter></function>\x02",
            "Use <function=weather> <\x01<function=weather><parameter=city>NYC</parameter></function>\x02",
        ] {
            assert!(accepts(inline_call), "{inline_call:?}");
            assert_eq!(
                qwen_special_args(&tokenizer, config.clone(), inline_call),
                json!({"city":"NYC"})
            );
        }
        for text in [
            "Avoid \x01",
            "Avoid \x01   ",
            "Avoid \x01<\x01",
            "Avoid <function=weather><\x01",
            "Use <function=weather> <tool_call><function=weather><parameter=city>NYC</parameter></function>\x02",
        ] {
            assert!(!accepts(text), "{text:?}");
        }
    }

    #[test]
    fn qwen_prose_may_mention_the_function_tag() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let schema = json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false});
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.reasoning = None;
        syntax.tools = Some(ToolParser {
            kind: ToolParserKind::QwenCoder,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        let mut out_cfg = OutputConfig {
            syntax,
            control_tokens: vec![],
            content: TaggedConfig {
                structured: false,
                start: OutputStart::Content,
                tools: vec![
                    json!({"type":"function","function":{"name":"weather","parameters":schema}}),
                ],
            },
            structured_allows_tools: false,
        };
        let env = OutputPipeline::grammar_envelope(&out_cfg).unwrap();
        let plan = ToolGrammarPlan {
            tools: vec![StrictToolSpec {
                name: "weather".into(),
                bare_alias: None,
                constraint: ToolConstraint::StrictSchema(&schema),
            }],
            syntax: Some((ToolParserKind::QwenCoder, 0, String::new())),
            dsml_token: None,
            allow_undeclared: true,
            require_call: false,
            single_call: true,
        };
        compiler
            .compile_presented_strict_tools(None, Some(&env), &plan, Some(&mut out_cfg.content))
            .unwrap();
        for text in [
            "Use <function=weather> to mark a call.",
            "Tags look like <function=weather> and <parameter=city>.",
            "Mention <function=weather> only.",
            "Use <parameterized> as an example.",
            "Use <function=weather> <parameterized> as prose.",
            "<function=>",
            "Use <function=weather extra> literally.",
            "Use <function=weather> <parameter name=q> literally.",
            "Use <function=weather> <b>here</b>.",
            "Use <function=weather> <3",
            "Use <tool_call><3",
            "Use <tool_call><foo> literally.",
            "Use <tool_call><tool_<b> literally.",
            "Use <tool_call><<3 in prose.",
            "Use <function=weather><<3 in prose.",
            "Use <function=weather><tool_<b> in prose.",
            "Use <function=weather></ function> x",
            "Use <function=weather></\nfunction> x",
            "Use `<tool_call>` to mark a call.",
            "Close with </tool_call>.",
            "Avoid </tool_call>",
            "Use <tool_call></tool_call><b> literally.",
            "Use </tool_call><b> literally.",
        ] {
            assert!(accepts_bytes(&compiler, &env, &plan, text, 256), "{text}");
            assert_prose_at_eos(&out_cfg, text);
        }
        // Backticks and chained `<` before `<tool_call>` do not escape a complete native invocation.
        for inline_call in [
            "Use `<tool_call><function=weather><parameter=city>NYC</parameter></function></tool_call>` to call.",
            "Use <tool_call><<tool_call><function=weather><parameter=city>NYC</parameter></function></tool_call>",
            "Use <function=weather><tool_call><function=weather><parameter=city>NYC</parameter></function></tool_call>",
            "Use <function=weather><function=weather><parameter=city>NYC</parameter></function>",
        ] {
            assert!(
                accepts_bytes(&compiler, &env, &plan, inline_call, 256),
                "{inline_call}"
            );
            assert_eq!(decoded_args(out_cfg.clone(), inline_call)["city"], "NYC");
        }
        for text in [
            "Avoid <tool_call>",
            "Avoid <tool_call>   ",
            "Avoid <tool_call><<tool_call>",
            "Avoid <function=weather><<tool_call>",
        ] {
            assert_unfinished_at_eos(&out_cfg, text);
        }
        for padded in [
            "Avoid <tool_call>",
            "Avoid <tool_call>   ",
            "Avoid <tool_call><<tool_call>",
            "Avoid <function=weather><<tool_call>",
            "<function=weather>< parameter =city>Paris</parameter></function>",
            "<function=weather><parameter = city>Paris</parameter></function>",
            "Avoid <function=weather>",
            "Avoid <function=weather>   ",
        ] {
            assert!(
                !accepts_bytes(&compiler, &env, &plan, padded, 256),
                "{padded}"
            );
        }
        let call = "<function=weather><parameter=city>Asia/Tokyo</parameter></function>";
        assert!(accepts_bytes(&compiler, &env, &plan, call, 256));
        assert!(accepts_bytes(
            &compiler,
            &env,
            &plan,
            &format!("Use <function=weather> then call {call}"),
            256
        ));
        assert!(!accepts_bytes(
            &compiler,
            &env,
            &plan,
            &format!("{call}\n{call}"),
            256
        ));
        assert!(accepts_bytes(
            &compiler,
            &env,
            &plan,
            &format!("First {call} then stop."),
            256
        ));
        assert!(!accepts_bytes(
            &compiler,
            &env,
            &plan,
            &format!("First {call} then {call}"),
            256
        ));
        let wrong = "<function=weather></function>";
        assert!(!accepts_bytes(&compiler, &env, &plan, wrong, 256));
        assert!(!accepts_bytes(
            &compiler,
            &env,
            &plan,
            &format!("Use <function=weather> then call {wrong}"),
            256
        ));
    }

    #[test]
    fn glm_prose_may_mention_the_tool_call_tag() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let zero_schema =
            json!({"type":"object","properties":{},"required":[],"additionalProperties":false});
        let city_schema = json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false});
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.reasoning = None;
        syntax.tools = Some(ToolParser {
            kind: ToolParserKind::GlmArgumentTags,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        let mut out_cfg = OutputConfig {
            syntax,
            control_tokens: vec![],
            content: TaggedConfig {
                structured: false,
                start: OutputStart::Content,
                tools: vec![
                    json!({"type":"function","function":{"name":"weather","strict":true,"parameters":zero_schema}}),
                    json!({"type":"function","function":{"name":"lookup","strict":true,"parameters":city_schema}}),
                ],
            },
            structured_allows_tools: false,
        };
        let env = OutputPipeline::grammar_envelope(&out_cfg).unwrap();
        let plan = ToolGrammarPlan {
            tools: vec![
                StrictToolSpec {
                    name: "weather".into(),
                    bare_alias: None,
                    constraint: ToolConstraint::StrictSchema(&zero_schema),
                },
                StrictToolSpec {
                    name: "lookup".into(),
                    bare_alias: None,
                    constraint: ToolConstraint::StrictSchema(&city_schema),
                },
            ],
            syntax: Some((ToolParserKind::GlmArgumentTags, 0, String::new())),
            dsml_token: None,
            allow_undeclared: true,
            require_call: false,
            single_call: true,
        };
        compiler
            .compile_presented_strict_tools(None, Some(&env), &plan, Some(&mut out_cfg.content))
            .unwrap();

        for text in [
            "Use `<tool_call>` to mark a call.",
            "Mention <tool_call> in prose.",
            "Use <tool_call>weather literally.",
            "Use <tool_call><3",
            "Avoid </tool_call>",
            "Mention <tool_call>>",
            "Mention <tool_call>weather>",
            "Mention <tool_call>weather <b>",
            "Mention <tool_call>weather<arg_keys>",
            "Mention <tool_call>weather</tool_calls>",
            "Mention <tool_call><tool_call> in prose.",
            "Mention <tool_call><<3 in prose.",
            "Mention <tool_call></tool_cal",
            "Mention <tool_call>   </tool_cal",
            "Mention <tool_call><arg_k",
            "Mention <tool_call>   <arg_k",
            "Mention <tool_call>weather <tool_call> in prose.",
            "Mention <tool_call>weather<arg<3 in prose.",
        ] {
            assert!(accepts_bytes(&compiler, &env, &plan, text, 256), "{text}");
            assert_prose_at_eos(&out_cfg, text);
        }

        for text in [
            "Avoid <tool_call>",
            "Avoid <tool_call>   ",
            "Avoid <tool_call>\u{a0}",
            "Avoid <tool_call>weather",
            "Avoid <tool_call>weather   ",
            "Avoid `<tool_call>`",
            "Avoid <tool_call><tool_call>",
            "Avoid <tool_call><<tool_call>",
            "Avoid <tool_call><tool_<tool_call>",
            "Avoid <tool_call>weather <tool_call>",
            "Avoid <tool_call>weather<<tool_call>",
            "Avoid <tool_call>weather<arg<tool_call>",
            "Mention <tool_call> in prose; avoid <tool_call>weather",
        ] {
            assert!(!accepts_bytes(&compiler, &env, &plan, text, 256), "{text}");
            assert_unfinished_at_eos(&out_cfg, text);
        }

        for tag in ["<arg_key>", "</tool_call>"] {
            for end in 1..tag.len() {
                for gap in ["", " \t", "\u{a0}"] {
                    let text = format!("Avoid <tool_call>weather{gap}{}", &tag[..end]);
                    assert!(!accepts_bytes(&compiler, &env, &plan, &text, 256), "{text}");
                    assert_unfinished_at_eos(&out_cfg, &text);
                }
            }
        }

        for inline_call in [
            "Use `<tool_call>weather</tool_call>` to call.".to_owned(),
            "Mention <tool_call><tool_call>weather</tool_call>".to_owned(),
        ]
        .into_iter()
        .chain((1.."<tool_call>".len()).map(|end| {
            format!(
                "Mention <tool_call>{}<tool_call>weather</tool_call>",
                &"<tool_call>"[..end]
            )
        })) {
            assert!(
                accepts_bytes(&compiler, &env, &plan, &inline_call, 256),
                "{inline_call}"
            );
            assert_eq!(decoded_args(out_cfg.clone(), &inline_call), json!({}));
        }
        let arg_call = "Mention <tool_call> first, then <tool_call>lookup<arg_key>city</arg_key><arg_value>Tokyo</arg_value></tool_call> done.";
        assert!(accepts_bytes(&compiler, &env, &plan, arg_call, 256));
        assert_eq!(decoded_args(out_cfg.clone(), arg_call)["city"], "Tokyo");
        assert!(!accepts_bytes(
            &compiler,
            &env,
            &plan,
            "<tool_call>weather</tool_call>\n<tool_call>weather</tool_call>",
            256,
        ));
    }

    #[test]
    fn qwen_and_glm_strict_parsers_preserve_30_digit_integers() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let big = "123456789012345678901234567890";
        let big_schema = json!({
            "type": "object",
            "$defs": {"BigInt": {"type": "integer"}},
            "properties": {
                "top": {"type": "integer"},
                "via_any": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                "via_ref": {"$ref": "#/$defs/BigInt"},
                "nested": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "arr": {"type": "array", "items": {"type": "integer"}}
                    },
                    "required": ["id", "arr"],
                    "additionalProperties": false
                }
            },
            "required": ["top", "via_any", "via_ref", "nested"],
            "additionalProperties": false
        });
        let validator = validate_strict_tool_schema(&compiler, "audit", &big_schema).unwrap();
        for (kind, wire) in [
            (
                ToolParserKind::QwenCoder,
                format!(
                    "<function=audit><parameter=top>{big}</parameter><parameter=via_any>{big}</parameter><parameter=via_ref>{big}</parameter><parameter=nested>{{\"id\":{big},\"arr\":[{big}]}}</parameter></function>"
                ),
            ),
            (
                ToolParserKind::GlmArgumentTags,
                format!(
                    "<tool_call>audit<arg_key>top</arg_key><arg_value>{big}</arg_value><arg_key>via_any</arg_key><arg_value>{big}</arg_value><arg_key>via_ref</arg_key><arg_value>{big}</arg_value><arg_key>nested</arg_key><arg_value>{{\"id\": {big}, \"arr\": [{big}]}}</arg_value></tool_call>"
                ),
            ),
        ] {
            let mut syn = crate::model::testing::metadata().frontend;
            syn.reasoning = None;
            syn.tools = Some(ToolParser {
                kind,
                wrapping_newlines: 0,
                tag_separator: String::new(),
                open: String::new(),
                close: String::new(),
                args_marker: String::new(),
                call_id_marker: String::new(),
            });
            let mut cfg = OutputConfig {
                syntax: syn,
                control_tokens: vec![],
                content: TaggedConfig {
                    structured: false,
                    start: OutputStart::Content,
                    tools: vec![json!({
                        "type": "function",
                        "function": {"name": "audit", "strict": true, "parameters": big_schema}
                    })],
                },
                structured_allows_tools: false,
            };
            let e = OutputPipeline::grammar_envelope(&cfg).unwrap();
            let p = ToolGrammarPlan {
                tools: vec![StrictToolSpec {
                    name: "audit".into(),
                    bare_alias: None,
                    constraint: ToolConstraint::StrictSchema(&big_schema),
                }],
                syntax: Some((kind, 0, String::new())),
                dsml_token: None,
                allow_undeclared: false,
                require_call: true,
                single_call: true,
            };
            compiler
                .compile_presented_strict_tools(None, Some(&e), &p, Some(&mut cfg.content))
                .unwrap();
            assert!(accepts_bytes(&compiler, &e, &p, &wire, 256), "{kind:?}");
            let mut pipe = OutputPipeline::new(cfg);
            let mut evs = pipe.push(crate::output::Input::Text(&wire)).unwrap();
            evs.extend(pipe.finish(crate::output::Termination::Eos).unwrap());
            let raw_args = evs
                .into_iter()
                .find_map(|ev| match ev {
                    crate::output::Event::ToolArguments { text, .. } => Some(text),
                    _ => None,
                })
                .unwrap_or_else(|| panic!("expected tool arguments for {kind:?}"));
            assert!(
                validator.validate(&raw_args).is_ok(),
                "{kind:?}: {raw_args}"
            );
            assert_eq!(
                raw_args.matches(big).count(),
                5,
                "{kind:?} lost 30-digit precision: {raw_args}"
            );
        }
    }

    #[test]
    fn tml_strict_parser_preserves_30_digit_integers() {
        let tokenizer = byte_tokenizer_with(&CONTROL_MARKERS);
        let controls: Vec<_> = CONTROL_MARKERS
            .iter()
            .map(|marker| (tokenizer.token_to_id(marker).unwrap(), (*marker).to_owned()))
            .collect();
        let compiler = GrammarCompiler::new(&tokenizer, 320, &[256, 257], &controls).unwrap();
        let big = "123456789012345678901234567890";
        let big_schema = json!({
            "type": "object",
            "$defs": {"BigInt": {"type": "integer"}},
            "properties": {
                "top": {"type": "integer"},
                "via_any": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                "via_ref": {"$ref": "#/$defs/BigInt"},
                "nested": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "arr": {"type": "array", "items": {"type": "integer"}}
                    },
                    "required": ["id", "arr"],
                    "additionalProperties": false
                }
            },
            "required": ["top", "via_any", "via_ref", "nested"],
            "additionalProperties": false
        });
        let validator = validate_strict_tool_schema(&compiler, "audit", &big_schema).unwrap();
        let mut syn = crate::model::testing::metadata().frontend;
        syn.reasoning = None;
        syn.tools = Some(ToolParser {
            kind: ToolParserKind::TmlJson,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        let mut cfg = OutputConfig {
            syntax: syn,
            control_tokens: controls.clone(),
            content: TaggedConfig {
                structured: false,
                start: OutputStart::RecipientHeader,
                tools: vec![json!({
                    "type": "function",
                    "function": {"name": "audit", "strict": true, "parameters": big_schema}
                })],
            },
            structured_allows_tools: false,
        };
        let env = OutputPipeline::grammar_envelope(&cfg).unwrap();
        let plan = ToolGrammarPlan {
            tools: vec![StrictToolSpec {
                name: "audit".into(),
                bare_alias: None,
                constraint: ToolConstraint::StrictSchema(&big_schema),
            }],
            syntax: Some((ToolParserKind::TmlJson, 0, String::new())),
            dsml_token: None,
            allow_undeclared: false,
            require_call: true,
            single_call: true,
        };
        let mut grammar = compiler
            .compile_presented_strict_tools(None, Some(&env), &plan, Some(&mut cfg.content))
            .unwrap();
        let invoke_id = tokenizer.token_to_id("<|content_invoke_tool_json|>").unwrap();
        let end_id = tokenizer.token_to_id("<|end_message|>").unwrap();
        let payload = format!(
            r#"{{"name":"audit","args":{{"top":{big},"via_any":{big},"via_ref":{big},"nested":{{"id":{big},"arr":[{big}]}}}}}}"#
        );
        for token in b"audit"
            .iter()
            .copied()
            .map(u32::from)
            .chain([invoke_id])
            .chain(payload.bytes().map(u32::from))
            .chain([end_id, 256])
        {
            grammar.advance(token).unwrap();
        }
        assert!(grammar.is_stopped());

        let mut pipe = OutputPipeline::new(cfg);
        let mut evs = pipe.push(Input::Text("audit")).unwrap();
        evs.extend(pipe.push(Input::Token(invoke_id)).unwrap());
        evs.extend(pipe.push(Input::Text("<|content_invoke_tool_json|>")).unwrap());
        evs.extend(pipe.push(Input::Text(&payload)).unwrap());
        evs.extend(pipe.push(Input::Token(end_id)).unwrap());
        evs.extend(pipe.push(Input::Text("<|end_message|>")).unwrap());
        evs.extend(pipe.finish(Termination::Eos).unwrap());

        let raw_args = evs
            .into_iter()
            .find_map(|ev| match ev {
                Event::ToolArguments { text, .. } => Some(text),
                _ => None,
            })
            .expect("expected TML strict tool arguments");
        validator.validate(&raw_args).unwrap();
        assert_eq!(
            raw_args.matches(big).count(),
            5,
            "TmlJson lost 30-digit precision: {raw_args}"
        );
    }

    #[test]
    fn glm_required_parallel_grammar_rejects_prose_and_accepts_multiple_calls() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let zero_schema =
            json!({"type":"object","properties":{},"required":[],"additionalProperties":false});
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.reasoning = None;
        syntax.tools = Some(ToolParser {
            kind: ToolParserKind::GlmArgumentTags,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        let mut out_cfg = OutputConfig {
            syntax,
            control_tokens: vec![],
            content: TaggedConfig {
                structured: false,
                start: OutputStart::Content,
                tools: vec![
                    json!({
                        "type": "function",
                        "function": {"name": "weather", "strict": true, "parameters": zero_schema}
                    }),
                    json!({"type": "function", "function": {"name": "free"}}),
                ],
            },
            structured_allows_tools: false,
        };
        let env = OutputPipeline::grammar_envelope(&out_cfg).unwrap();
        let req_par_plan = ToolGrammarPlan {
            tools: vec![
                StrictToolSpec {
                    name: "weather".into(),
                    bare_alias: None,
                    constraint: ToolConstraint::StrictSchema(&zero_schema),
                },
                StrictToolSpec {
                    name: "free".into(),
                    bare_alias: None,
                    constraint: ToolConstraint::Free,
                },
            ],
            syntax: Some((ToolParserKind::GlmArgumentTags, 0, String::new())),
            dsml_token: None,
            allow_undeclared: false,
            require_call: true,
            single_call: false,
        };
        compiler
            .compile_presented_strict_tools(
                None,
                Some(&env),
                &req_par_plan,
                Some(&mut out_cfg.content),
            )
            .unwrap();
        assert!(!accepts_bytes(
            &compiler,
            &env,
            &req_par_plan,
            "Mention <tool_call> in prose.",
            256
        ));
        assert!(accepts_bytes(
            &compiler,
            &env,
            &req_par_plan,
            "<tool_call>weather</tool_call>\n<tool_call>free<arg_key>x</arg_key><arg_value>1</arg_value></tool_call>",
            256
        ));
    }

    #[test]
    fn strict_const_and_enum_enforce_exact_integer_range() {
        let c = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let large: Value = serde_json::from_slice(b"1234567890123456789012345").unwrap();
        assert!(large.is_f64());
        assert!(unsupported_strict_literal(&large));
        let rounded: Value = serde_json::from_slice(b"9007199254740993.0").unwrap();
        assert_eq!(rounded.as_f64(), Some(9_007_199_254_740_992.0));
        assert!(unsupported_strict_literal(&rounded));

        for raw_lit in [
            "9007199254740992",
            "-9007199254740992",
            "9007199254740993",
            "-9007199254740993",
            "18446744073709551615",
            "1234567890123456789012345",
            "9007199254740993.0",
            "1e20",
        ] {
            for ty in [None, Some("\"integer\""), Some("\"number\"")] {
                let ty_kv = ty.map(|t| format!("\"type\":{t},")).unwrap_or_default();
                let const_doc: Value = serde_json::from_str(&format!(
                    r#"{{"type":"object","properties":{{"n":{{{ty_kv}"const":{raw_lit}}}}},"required":["n"],"additionalProperties":false}}"#
                ))
                .unwrap();
                let err = validate_strict_tool_schema(&c, "f", &const_doc)
                    .err()
                    .unwrap_or_else(|| panic!("admitted const {raw_lit} with {ty:?}"))
                    .to_string();
                assert!(
                    err.contains("exact 53-bit") || err.contains("outside its declared type"),
                    "{raw_lit} ({ty:?}): {err}"
                );

                let enum_doc: Value = serde_json::from_str(&format!(
                    r#"{{"type":"object","properties":{{"n":{{{ty_kv}"enum":[1,{raw_lit}]}}}},"required":["n"],"additionalProperties":false}}"#
                ))
                .unwrap();
                let err = validate_strict_tool_schema(&c, "f", &enum_doc)
                    .err()
                    .unwrap_or_else(|| panic!("admitted enum {raw_lit} with {ty:?}"))
                    .to_string();
                assert!(
                    err.contains("exact 53-bit") || err.contains("outside its declared type"),
                    "{raw_lit} ({ty:?}): {err}"
                );
            }
        }

        // Endpoint gate at ±(2^53 - 1): accepted at admission, accepts exact value, rejects neighbours.
        for (exact, prev, next) in [
            ("9007199254740991", "9007199254740990", "9007199254740992"),
            (
                "-9007199254740991",
                "-9007199254740992",
                "-9007199254740990",
            ),
        ] {
            for prop in [
                format!(r#"{{"type":"integer","const":{exact}}}"#),
                format!(r#"{{"type":"integer","enum":[{exact}]}}"#),
            ] {
                let doc: Value = serde_json::from_str(&format!(
                    r#"{{"type":"object","properties":{{"n":{prop}}},"required":["n"],"additionalProperties":false}}"#
                ))
                .unwrap();
                let g = validate_strict_tool_schema(&c, "f", &doc).unwrap();
                assert!(g.validate(&format!(r#"{{"n":{exact}}}"#)).is_ok(), "{prop}");
                assert!(
                    g.validate(&format!(r#"{{"n":{prev}}}"#)).is_err(),
                    "{prop} prev"
                );
                assert!(
                    g.validate(&format!(r#"{{"n":{next}}}"#)).is_err(),
                    "{prop} next"
                );
            }
        }

        // Small decimal and string-encoded long IDs remain valid.
        let dec_doc = json!({"type":"object","properties":{"x":{"type":"number","const":1.25},"id":{"type":"string","const":"1234567890123456789012345"}},"required":["x","id"],"additionalProperties":false});
        let g = validate_strict_tool_schema(&c, "f", &dec_doc).unwrap();
        assert!(
            g.validate(r#"{"x":1.25,"id":"1234567890123456789012345"}"#)
                .is_ok()
        );
    }

    #[test]
    fn qwen_free_body_cannot_cross_a_tool_boundary() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let schema = json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false});
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.reasoning = None;
        syntax.tools = Some(ToolParser {
            kind: ToolParserKind::QwenCoder,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        let mut out_cfg = OutputConfig {
            syntax,
            control_tokens: vec![],
            content: TaggedConfig {
                structured: false,
                start: OutputStart::Content,
                tools: vec![
                    json!({"type":"function","function":{"name":"free"}}),
                    json!({"type":"function","function":{"name":"weather","strict":true,"parameters":schema}}),
                ],
            },
            structured_allows_tools: false,
        };
        let env = OutputPipeline::grammar_envelope(&out_cfg).unwrap();
        let plan = ToolGrammarPlan {
            tools: vec![
                StrictToolSpec {
                    name: "free".into(),
                    bare_alias: None,
                    constraint: ToolConstraint::Free,
                },
                StrictToolSpec {
                    name: "weather".into(),
                    bare_alias: None,
                    constraint: ToolConstraint::StrictSchema(&schema),
                },
            ],
            syntax: Some((ToolParserKind::QwenCoder, 0, String::new())),
            dsml_token: None,
            allow_undeclared: true,
            require_call: false,
            single_call: true,
        };
        compiler
            .compile_presented_strict_tools(None, Some(&env), &plan, Some(&mut out_cfg.content))
            .unwrap();
        for (text, want) in [
            ("<function=free><parameter=x>1</parameter></function>", true),
            ("<function=free>plain body</function>", true),
            (
                "<function=free>< parameter =x>1</ parameter></function>",
                true,
            ),
            (
                "<function=other>< parameter =x>1</ parameter></function>",
                true,
            ),
            (
                "<function=free>a</tool_call><tool_call><function=weather><parameter=city>NYC</parameter></function>",
                false,
            ),
            ("<tool_call><function=free>a</function></tool_call>", false),
            (
                "<tool_call><function=free><parameter=x>1</parameter></function></tool_call>",
                true,
            ),
            (
                "<function=weather><parameter=city>NYC</parameter></function>",
                true,
            ),
            (
                "<function=free><parameter=x>1<function=weather><parameter=city>NYC</parameter></function></parameter></function>",
                false,
            ),
            (
                "<function=free><tool_call><function=weather><parameter=city>NYC</parameter></function>",
                false,
            ),
        ] {
            let got = accepts_bytes(&compiler, &env, &plan, text, 256);
            assert_eq!(got, want, "{text}");
        }
        let padded = "<function=free>< parameter =x>1</ parameter></function>";
        assert_eq!(decoded_args(out_cfg, padded)["x"], "1");
    }

    #[test]
    fn strict_wire_grammars_reject_schema_violations_during_generation() {
        #[derive(Clone, Copy)]
        enum Constraint {
            MinLength,
            Pattern,
            Enum,
            NumericRange,
            Decimal,
            NestedDecimal,
        }

        #[derive(Clone, Copy)]
        struct Case {
            name: &'static str,
            kind: ToolParserKind,
            separator: &'static str,
            start: OutputStart,
            controls: &'static [&'static str],
            valid: &'static str,
            invalid: &'static str,
            constraint: Constraint,
        }

        let cases = [
            Case {
                name: "Qwen",
                kind: ToolParserKind::QwenCoder,
                separator: "",
                start: OutputStart::Content,
                controls: &[],
                constraint: Constraint::MinLength,
                valid: "<function=weather><parameter=value>ok</parameter></function>",
                invalid: "<function=weather><parameter=value>x</parameter></function>",
            },
            Case {
                name: "GLM",
                kind: ToolParserKind::GlmArgumentTags,
                separator: "",
                start: OutputStart::Content,
                controls: &[],
                constraint: Constraint::Pattern,
                valid: "<tool_call>weather<arg_key>value</arg_key><arg_value>OK</arg_value></tool_call>",
                invalid: "<tool_call>weather<arg_key>value</arg_key><arg_value>no</arg_value></tool_call>",
            },
            Case {
                name: "DSML",
                kind: ToolParserKind::Dsml,
                separator: "",
                start: OutputStart::Content,
                controls: &["｜DSML｜"],
                constraint: Constraint::Enum,
                valid: "<｜DSML｜tool_calls><｜DSML｜invoke name=\"weather\"><｜DSML｜parameter name=\"value\" string=\"true\">allowed</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>",
                invalid: "<｜DSML｜tool_calls><｜DSML｜invoke name=\"weather\"><｜DSML｜parameter name=\"value\" string=\"true\">denied</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>",
            },
            Case {
                name: "TML",
                kind: ToolParserKind::TmlJson,
                separator: "",
                start: OutputStart::RecipientHeader,
                controls: &CONTROL_MARKERS,
                constraint: Constraint::NumericRange,
                valid: "weather<|content_invoke_tool_json|>{\"name\":\"weather\",\"args\":{\"value\":2}}<|end_message|>",
                invalid: "weather<|content_invoke_tool_json|>{\"name\":\"weather\",\"args\":{\"value\":4}}<|end_message|>",
            },
            Case {
                name: "Qwen nested Decimal",
                kind: ToolParserKind::QwenCoder,
                separator: "",
                start: OutputStart::Content,
                controls: &[],
                constraint: Constraint::NestedDecimal,
                valid: r#"<function=weather><parameter=value>{"price":"-.05"}</parameter></function>"#,
                invalid: r#"<function=weather><parameter=value>{"price":"-."}</parameter></function>"#,
            },
            Case {
                name: "GLM nested Decimal",
                kind: ToolParserKind::GlmArgumentTags,
                separator: "",
                start: OutputStart::Content,
                controls: &[],
                constraint: Constraint::NestedDecimal,
                valid: r#"<tool_call>weather<arg_key>value</arg_key><arg_value>{"price":"0."}</arg_value></tool_call>"#,
                invalid: r#"<tool_call>weather<arg_key>value</arg_key><arg_value>{"price":"."}</arg_value></tool_call>"#,
            },
            Case {
                name: "DSML Decimal",
                kind: ToolParserKind::Dsml,
                separator: "",
                start: OutputStart::Content,
                controls: &["｜DSML｜"],
                constraint: Constraint::Decimal,
                valid: r#"<｜DSML｜tool_calls><｜DSML｜invoke name="weather"><｜DSML｜parameter name="value" string="true">+.5</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>"#,
                invalid: r#"<｜DSML｜tool_calls><｜DSML｜invoke name="weather"><｜DSML｜parameter name="value" string="true">+.</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>"#,
            },
            Case {
                name: "TML Decimal",
                kind: ToolParserKind::TmlJson,
                separator: "",
                start: OutputStart::RecipientHeader,
                controls: &CONTROL_MARKERS,
                constraint: Constraint::Decimal,
                valid: r#"weather<|content_invoke_tool_json|>{"name":"weather","args":{"value":"-12."}}<|end_message|>"#,
                invalid: r#"weather<|content_invoke_tool_json|>{"name":"weather","args":{"value":"1e5"}}<|end_message|>"#,
            },
            Case {
                name: "Delimited JSON Decimal",
                kind: ToolParserKind::DelimitedArgsJson,
                separator: "",
                start: OutputStart::Content,
                controls: &["[TOOL_CALLS]", "[ARGS]"],
                constraint: Constraint::Decimal,
                valid: r#"[TOOL_CALLS]weather[ARGS]{"value":"0."}"#,
                invalid: r#"[TOOL_CALLS]weather[ARGS]{"value":"."}"#,
            },
        ];

        for case in cases {
            let value_schema = match case.constraint {
                Constraint::MinLength => json!({"type": "string", "minLength": 2}),
                Constraint::Pattern => json!({"type": "string", "pattern": "^[A-Z]{2}$"}),
                Constraint::Enum => json!({"enum": ["allowed"]}),
                Constraint::NumericRange => {
                    json!({"type": "integer", "minimum": 1, "maximum": 3})
                }
                Constraint::Decimal => decimal_schema(),
                // Function and argument tags cannot disambiguate raw strings from numbers.
                Constraint::NestedDecimal => json!({
                    "type": "object", "additionalProperties": false, "required": ["price"],
                    "properties": {"price": decimal_schema()}
                }),
            };
            let schema = json!({
                "type": "object",
                "properties": {"value": value_schema},
                "required": ["value"],
                "additionalProperties": false
            });
            let tokenizer = byte_tokenizer_with(case.controls);
            let controls: Vec<_> = case
                .controls
                .iter()
                .map(|marker| (tokenizer.token_to_id(marker).unwrap(), (*marker).to_owned()))
                .collect();
            let compiler = GrammarCompiler::new(&tokenizer, 320, &[256, 257], &controls).unwrap();
            let _validator = validate_strict_tool_schema(&compiler, "weather", &schema).unwrap();
            let mut syntax = crate::model::testing::metadata().frontend;
            syntax.reasoning = None;
            syntax.tools = Some(ToolParser {
                kind: case.kind,
                wrapping_newlines: 0,
                tag_separator: case.separator.into(),
                open: if case.kind == ToolParserKind::DelimitedArgsJson {
                    "[TOOL_CALLS]".into()
                } else {
                    String::new()
                },
                close: String::new(),
                args_marker: if case.kind == ToolParserKind::DelimitedArgsJson {
                    "[ARGS]".into()
                } else {
                    String::new()
                },
                call_id_marker: String::new(),
            });
            let config = OutputConfig {
                syntax,
                control_tokens: controls.clone(),
                content: TaggedConfig {
                    structured: false,
                    start: case.start,
                    tools: vec![
                        json!({"type":"function","function":{"name":"weather","parameters":schema}}),
                    ],
                },
                structured_allows_tools: false,
            };
            let envelope = OutputPipeline::grammar_envelope(&config).unwrap();
            let plan = ToolGrammarPlan {
                tools: vec![StrictToolSpec {
                    name: "weather".into(),
                    bare_alias: None,
                    constraint: ToolConstraint::StrictSchema(&schema),
                }],
                syntax: Some((case.kind, 0, case.separator.into())),
                dsml_token: (case.kind == ToolParserKind::Dsml).then(|| {
                    controls
                        .iter()
                        .find(|(_, marker)| marker == "｜DSML｜")
                        .cloned()
                        .unwrap()
                }),
                allow_undeclared: false,
                require_call: true,
                single_call: true,
            };
            let encode = |wire: &str| {
                let mut tokens = Vec::new();
                let mut rest = wire;
                while let Some((at, id, marker)) = controls
                    .iter()
                    .filter_map(|(id, marker)| {
                        rest.find(marker).map(|at| (at, *id, marker.as_str()))
                    })
                    .min_by_key(|(at, _, _)| *at)
                {
                    tokens.extend(rest[..at].bytes().map(u32::from));
                    tokens.push(id);
                    rest = &rest[at + marker.len()..];
                }
                tokens.extend(rest.bytes().map(u32::from));
                tokens
            };

            let mut valid = compiler
                .compile_with_strict_tools(None, Some(&envelope), &plan)
                .unwrap();
            for (at, token) in encode(case.valid).into_iter().chain([256]).enumerate() {
                valid.advance(token).unwrap_or_else(|error| {
                    panic!(
                        "{} grammar rejected valid wire token {at}: {error}",
                        case.name
                    )
                });
            }

            let mut invalid = compiler
                .compile_with_strict_tools(None, Some(&envelope), &plan)
                .unwrap();
            let rejected = encode(case.invalid)
                .into_iter()
                .enumerate()
                .find_map(|(at, token)| invalid.advance(token).is_err().then_some(at));
            assert!(
                rejected.is_some(),
                "{} grammar accepted a schema-violating value through constrained generation",
                case.name
            );
        }
    }

    #[test]
    fn dsml_ordinary_marker_spelling_stays_inside_strict_string() {
        let marker = "｜DSML｜";
        let tokenizer = byte_tokenizer_with(&[marker]);
        let marker_id = tokenizer.token_to_id(marker).unwrap();
        let controls = vec![(marker_id, marker.to_owned())];
        let compiler = GrammarCompiler::new(&tokenizer, 320, &[256, 257], &controls).unwrap();
        let schema = json!({
            "type": "object",
            "properties": {"rationale": {"type": "string"}},
            "required": ["rationale"],
            "additionalProperties": false
        });
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.reasoning = None;
        syntax.tools = Some(ToolParser {
            kind: ToolParserKind::Dsml,
            wrapping_newlines: 0,
            tag_separator: " ".into(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        let config = OutputConfig {
            syntax,
            control_tokens: controls,
            content: TaggedConfig {
                structured: false,
                start: OutputStart::Content,
                tools: vec![json!({"type":"function","function":{
                    "name":"note","strict":true,"parameters":schema
                }})],
            },
            structured_allows_tools: false,
        };
        let envelope = OutputPipeline::grammar_envelope(&config).unwrap();
        let plan = ToolGrammarPlan {
            tools: vec![StrictToolSpec {
                name: "note".into(),
                bare_alias: None,
                constraint: ToolConstraint::StrictSchema(&schema),
            }],
            syntax: Some((ToolParserKind::Dsml, 0, " ".into())),
            dsml_token: Some((marker_id, marker.into())),
            allow_undeclared: false,
            require_call: true,
            single_call: true,
        };
        let pieces = [
            (false, "<"),
            (true, marker),
            (false, " calls><"),
            (true, marker),
            (false, " invoke name=\"note\"><"),
            (true, marker),
            (
                false,
                " parameter name=\"rationale\" string=\"true\">before </",
            ),
            // The decoded spelling arrives without its control-token ID.
            (false, marker),
            (false, " parameter> after</"),
            (true, marker),
            (false, " parameter></"),
            (true, marker),
            (false, " invoke></"),
            (true, marker),
            (false, " calls>"),
        ];

        let mut grammar = compiler
            .compile_with_strict_tools(None, Some(&envelope), &plan)
            .unwrap();
        let mut parser = OutputPipeline::new(config);
        let mut events = Vec::new();
        for (special, text) in pieces {
            if special {
                grammar.advance(marker_id).unwrap();
                events.extend(parser.push(Input::Token(marker_id)).unwrap());
            } else {
                for byte in text.bytes() {
                    grammar.advance(u32::from(byte)).unwrap();
                }
            }
            events.extend(parser.push(Input::Text(text)).unwrap());
        }
        grammar.advance(256).unwrap();
        assert!(grammar.is_stopped());
        events.extend(parser.finish(Termination::Eos).unwrap());

        let arguments: String = events
            .iter()
            .filter_map(|event| match event {
                Event::ToolArguments { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            serde_json::from_str::<Value>(&arguments).unwrap(),
            json!({"rationale":"before </｜DSML｜ parameter> after"})
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, Event::ToolBegin { name, .. } if name == "note"))
                .count(),
            1
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, Event::ToolEnd { .. }))
                .count(),
            1
        );
    }

    #[test]
    #[ignore = "requires FLARE_DEEPSEEK_TEST_SNAPSHOT pointing to DeepSeek-V4.1-Flash-1017"]
    fn ds41_checkpoint_strict_dsml_fixture_replays_complete_masks() {
        let snapshot = std::path::PathBuf::from(
            std::env::var_os("FLARE_DEEPSEEK_TEST_SNAPSHOT")
                .expect("FLARE_DEEPSEEK_TEST_SNAPSHOT is required"),
        );
        let tokenizer = tokenizers::Tokenizer::from_file(snapshot.join("tokenizer.json")).unwrap();
        assert_eq!(tokenizer.get_vocab_size(true), 129_280);
        assert_eq!(tokenizer.token_to_id("｜DSML｜"), Some(128_825));

        let schema = json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "minLength": 16,
                    "maxLength": 96,
                    "pattern": "^[A-Za-z0-9_ ./:-]+$"
                },
                "roots": {
                    "type": "array",
                    "prefixItems": [
                        {"const": "src"},
                        {"const": "tests"},
                        {"const": "docs"},
                        {"const": "examples"}
                    ],
                    "minItems": 4,
                    "maxItems": 4
                },
                "options": {
                    "type": "object",
                    "properties": {
                        "case_sensitive": {"type": "boolean"},
                        "max_results": {
                            "type": "integer",
                            "minimum": 8,
                            "maximum": 32
                        },
                        "context_lines": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 8
                        },
                        "include": {
                            "type": "array",
                            "prefixItems": [
                                {"const": "definitions"},
                                {"const": "references"},
                                {"const": "comments"},
                                {"const": "tests"}
                            ],
                            "minItems": 4,
                            "maxItems": 4
                        }
                    },
                    "required": [
                        "case_sensitive",
                        "max_results",
                        "context_lines",
                        "include"
                    ],
                    "additionalProperties": false
                },
                "rationale": {
                    "type": "string",
                    "minLength": 256,
                    "maxLength": 384
                }
            },
            "required": ["query", "roots", "options", "rationale"],
            "additionalProperties": false
        });
        let delimiters = [(128_825, "｜DSML｜".to_owned())];
        let compiler = GrammarCompiler::new(&tokenizer, 129_280, &[1], &delimiters).unwrap();
        let _validator =
            validate_strict_tool_schema(&compiler, "plan_local_code_search", &schema).unwrap();
        let envelope = OutputEnvelope {
            delimited_args: None,
            recipient: None,
            reasoning_end: None,
            tool: Some(("<｜DSML｜ calls>".into(), "</｜DSML｜ calls>".into())),
            function: None,
            tool_ends_reasoning: false,
            tool_body_start: true,
            response: None,
            message_close: None,
        };
        let plan = ToolGrammarPlan {
            tools: vec![StrictToolSpec {
                name: "plan_local_code_search".into(),
                bare_alias: None,
                constraint: ToolConstraint::StrictSchema(&schema),
            }],
            syntax: Some((ToolParserKind::Dsml, 0, " ".into())),
            dsml_token: Some((128_825, "｜DSML｜".into())),
            allow_undeclared: false,
            require_call: true,
            single_call: true,
        };
        let wire = |query: &str, rationale: &str| {
            format!(
                "\n<｜DSML｜ invoke name=\"plan_local_code_search\">\n\
                 <｜DSML｜ parameter name=\"query\" string=\"true\">{query}</｜DSML｜ parameter>\n\
                 <｜DSML｜ parameter name=\"roots\" string=\"false\">[\"src\",\"tests\",\"docs\",\"examples\"]</｜DSML｜ parameter>\n\
                 <｜DSML｜ parameter name=\"options\" string=\"false\">{{\"case_sensitive\":false,\"max_results\":24,\"context_lines\":4,\"include\":[\"definitions\",\"references\",\"comments\",\"tests\"]}}</｜DSML｜ parameter>\n\
                 <｜DSML｜ parameter name=\"rationale\" string=\"true\">{rationale}</｜DSML｜ parameter>\n\
                 </｜DSML｜ invoke>\n\
                 </｜DSML｜ calls>"
            )
        };
        let rationale_prefix = "Inspect local CPU temperature definitions, references, comments, and tests across the four requested roots. Trace sensor reads, platform adapters, ownership, and error handling so the plan remains local and read-only. ";
        assert!(rationale_prefix.len() < 320);
        let rationale = format!(
            "{rationale_prefix}{}",
            "x".repeat(320 - rationale_prefix.len())
        );
        assert_eq!(rationale.chars().count(), 320);

        let replay = |query: &str, rationale: &str, accepted: bool| {
            let encoded = tokenizer.encode(wire(query, rationale), false).unwrap();
            assert_eq!(
                encoded
                    .get_ids()
                    .iter()
                    .filter(|&&token| token == 128_825)
                    .count(),
                11
            );
            let mut tokens = encoded.get_ids().to_vec();
            tokens.push(1);
            let mut grammar = compiler
                .compile_presented_strict_tools(None, Some(&envelope), &plan, None)
                .unwrap();
            let rejection = tokens.into_iter().enumerate().find_map(|(at, token)| {
                grammar.advance(token).err().map(|error| (at, token, error))
            });
            if accepted {
                assert!(
                    rejection.is_none(),
                    "valid fixture rejected at {rejection:?}"
                );
                assert!(grammar.is_stopped());
            } else {
                assert!(rejection.is_some(), "invalid fixture was accepted");
            }
        };

        replay("local CPU temperature source search", &rationale, true);
        replay("short", &rationale, false);
        replay(&"a".repeat(97), &rationale, false);
        replay("local CPU temperature?", &rationale, false);
        replay(
            "local CPU temperature source search",
            &"r".repeat(255),
            false,
        );
        replay(
            "local CPU temperature source search",
            &"r".repeat(385),
            false,
        );
    }

    #[test]
    #[ignore = "requires FLARE_DEEPSEEK_TEST_SNAPSHOT pointing to DeepSeek-V4.1-Flash"]
    fn ds41_checkpoint_free_dsml_required_and_named_replay() {
        let snapshot = std::path::PathBuf::from(
            std::env::var_os("FLARE_DEEPSEEK_TEST_SNAPSHOT")
                .expect("FLARE_DEEPSEEK_TEST_SNAPSHOT is required"),
        );
        let tokenizer = tokenizers::Tokenizer::from_file(snapshot.join("tokenizer.json")).unwrap();
        assert_eq!(tokenizer.get_vocab_size(true), 129_280);
        assert_eq!(tokenizer.token_to_id("｜DSML｜"), Some(128_825));

        let delimiters = [(128_825, "｜DSML｜".to_owned())];
        let compiler = GrammarCompiler::new(&tokenizer, 129_280, &[1], &delimiters).unwrap();
        let envelope = OutputEnvelope {
            recipient: None,
            delimited_args: None,
            reasoning_end: Some("</think>".into()),
            tool: Some(("<｜DSML｜ calls>".into(), "</｜DSML｜ calls>".into())),
            function: None,
            tool_ends_reasoning: false,
            tool_body_start: false,
            response: None,
            message_close: None,
        };
        let plan = ToolGrammarPlan {
            tools: vec![StrictToolSpec {
                name: "calculator".into(),
                bare_alias: None,
                constraint: ToolConstraint::Free,
            }],
            syntax: Some((ToolParserKind::Dsml, 0, " ".into())),
            dsml_token: Some((128_825, "｜DSML｜".into())),
            allow_undeclared: false,
            require_call: true,
            single_call: false,
        };

        let replay = |text: &str, accepted: bool| {
            let encoded = tokenizer.encode(text, false).unwrap();
            let mut tokens = encoded.get_ids().to_vec();
            tokens.push(1);
            let mut grammar = compiler
                .compile_presented_strict_tools(None, Some(&envelope), &plan, None)
                .unwrap();
            let rejection = tokens.into_iter().enumerate().find_map(|(at, token)| {
                grammar.advance(token).err().map(|error| (at, token, error))
            });
            if accepted {
                assert!(
                    rejection.is_none(),
                    "valid replay rejected at {rejection:?} for {text:?}"
                );
                assert!(grammar.is_stopped());
            } else {
                assert!(rejection.is_some(), "invalid replay was accepted: {text:?}");
            }
        };

        // Valid thinking + declared free DSML tool call (R2/R4/R5).
        replay(
            "Need to compute 7 * 8.</think><｜DSML｜ calls>\n\
             <｜DSML｜ invoke name=\"calculator\">\n\
             <｜DSML｜ parameter name=\"expression\" string=\"true\">7 * 8</｜DSML｜ parameter>\n\
             </｜DSML｜ invoke>\n\
             </｜DSML｜ calls>",
            true,
        );
        // Plain prose answer after </think> must be rejected.
        replay("Need to compute 7 * 8.</think>The answer is 56.", false);
        // Pre-tool prose before <｜DSML｜ calls> must be rejected.
        replay(
            "Need to compute 7 * 8.</think>Calling calculator now: <｜DSML｜ calls>\n\
             <｜DSML｜ invoke name=\"calculator\">\n\
             <｜DSML｜ parameter name=\"expression\" string=\"true\">7 * 8</｜DSML｜ parameter>\n\
             </｜DSML｜ invoke>\n\
             </｜DSML｜ calls>",
            false,
        );
        // Undeclared tool name under named/required must be rejected.
        replay(
            "Need to compute 7 * 8.</think><｜DSML｜ calls>\n\
             <｜DSML｜ invoke name=\"other_tool\">\n\
             <｜DSML｜ parameter name=\"x\" string=\"true\">1</｜DSML｜ parameter>\n\
             </｜DSML｜ invoke>\n\
             </｜DSML｜ calls>",
            false,
        );
    }

    #[test]
    fn custom_tool_codex_apply_patch_lark_and_regex_constrain_all_supported_dialects() {
        const APPLY_PATCH_LARK: &str = "\
start: begin_patch hunk+ end_patch
begin_patch: \"*** Begin Patch\" LF
end_patch: \"*** End Patch\" LF?

hunk: add_hunk | delete_hunk | update_hunk
add_hunk: \"*** Add File: \" filename LF add_line+
delete_hunk: \"*** Delete File: \" filename LF
update_hunk: \"*** Update File: \" filename LF change_move? change?

filename: /(.+)/
add_line: \"+\" /(.*)/ LF -> line

change_move: \"*** Move to: \" filename LF
change: (change_context | change_line)+ eof_line?
change_context: (\"@@\" | \"@@ \" /(.+)/) LF
change_line: (\"+\" | \"-\" | \" \") /(.*)/ LF
eof_line: \"*** End of File\" LF

%import common.LF
";
        let valid_patch = "\
*** Begin Patch
*** Update File: src/lib.rs
@@ fn greet()
-let x = 1;
+let x = 2;
*** Add File: notes.txt
+hello world
*** End Patch";
        let valid_patch_lf = format!("{valid_patch}\n");
        let invalid_patch = "not a valid patch body";

        // Standalone Lark validation rejects @subgrammar references (including @lark_grammar)
        // while keeping legitimate literal "@" (such as "@@ " in apply_patch.lark).
        let base_compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let patch_validator = base_compiler.compile_text("lark", APPLY_PATCH_LARK).unwrap();
        patch_validator.validate(valid_patch).unwrap();
        patch_validator.validate(&valid_patch_lf).unwrap();
        assert!(patch_validator.validate(invalid_patch).is_err());
        assert!(base_compiler.compile_text("lark", "start: @lark_grammar").is_err());
        assert!(base_compiler.compile_text("lark", "start: @plain_answer").is_err());

        // 1. QwenCoder (wrapping_newlines = 0 and 1): mixed free + custom Lark + regex.
        for wrapping in [0usize, 1] {
            let nl = if wrapping > 0 { "\n" } else { "" };
            let mut syntax = crate::model::testing::metadata().frontend;
            syntax.reasoning = None;
            syntax.tools = Some(ToolParser {
                kind: ToolParserKind::QwenCoder,
                wrapping_newlines: wrapping as u32,
                tag_separator: String::new(),
                open: String::new(),
                close: String::new(),
                args_marker: String::new(),
                call_id_marker: String::new(),
            });
            let mut out_cfg = OutputConfig {
                syntax,
                control_tokens: vec![],
                content: TaggedConfig {
                    structured: false,
                    start: OutputStart::Content,
                    tools: vec![
                        json!({"type":"function","function":{"name":"exec_command","parameters":{"type":"object","properties":{"cmd":{"type":"string"}}}}}),
                        json!({"type":"function","function":{"name":"apply_patch","parameters":{"type":"object","properties":{"input":{"type":"string"}},"required":["input"]}}}),
                        json!({"type":"function","function":{"name":"record_id","parameters":{"type":"object","properties":{"input":{"type":"string"}},"required":["input"]}}}),
                    ],
                },
                structured_allows_tools: false,
            };
            let env = OutputPipeline::grammar_envelope(&out_cfg).unwrap();
            let plan = ToolGrammarPlan {
                tools: vec![
                    StrictToolSpec {
                        name: "exec_command".into(),
                        bare_alias: None,
                        constraint: ToolConstraint::Free,
                    },
                    StrictToolSpec {
                        name: "apply_patch".into(),
                        bare_alias: None,
                        constraint: ToolConstraint::CustomGrammar {
                            syntax: "lark",
                            source: APPLY_PATCH_LARK,
                        },
                    },
                    StrictToolSpec {
                        name: "record_id".into(),
                        bare_alias: None,
                        constraint: ToolConstraint::CustomGrammar {
                            syntax: "regex",
                            source: "^ID-[0-9]+$",
                        },
                    },
                ],
                syntax: Some((ToolParserKind::QwenCoder, wrapping, String::new())),
                dsml_token: None,
                allow_undeclared: true,
                require_call: false,
                single_call: false,
            };
            base_compiler
                .compile_presented_strict_tools(None, Some(&env), &plan, Some(&mut out_cfg.content))
                .unwrap();

            // Valid apply_patch without trailing LF (and with trailing LF when wrapped).
            let patch_wire = format!(
                "<tool_call><function=apply_patch><parameter=input>{nl}{valid_patch}{nl}</parameter></function></tool_call>"
            );
            assert!(
                accepts_bytes(&base_compiler, &env, &plan, &patch_wire, 256),
                "qwen wrapping={wrapping} rejected valid apply_patch"
            );
            let patch_wire_lf = format!(
                "<tool_call><function=apply_patch><parameter=input>{nl}{valid_patch_lf}{nl}</parameter></function></tool_call>"
            );
            assert!(
                accepts_bytes(&base_compiler, &env, &plan, &patch_wire_lf, 256),
                "qwen wrapping={wrapping} rejected valid apply_patch with trailing LF"
            );
            // Round-trip through OutputPipeline and TextGrammar validator.
            for (wire, expected) in [(&patch_wire, valid_patch), (&patch_wire_lf, valid_patch_lf.as_str())] {
                let mut pipeline = OutputPipeline::new(out_cfg.clone());
                let mut events = pipeline.push(Input::Text(wire)).unwrap();
                events.extend(pipeline.finish(Termination::Eos).unwrap());
                let args: String = events
                    .iter()
                    .filter_map(|e| match e {
                        Event::ToolArguments { text, .. } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect();
                let parsed: Value = serde_json::from_str(&args).unwrap();
                let input = parsed["input"].as_str().unwrap();
                assert_eq!(input, expected);
                patch_validator.validate(input).unwrap();
            }

            // Invalid apply_patch rejected even under tool_choice=auto (no undeclared bypass).
            let bad_patch_wire = format!(
                "<tool_call><function=apply_patch><parameter=input>{nl}{invalid_patch}{nl}</parameter></function></tool_call>"
            );
            assert!(!accepts_bytes(&base_compiler, &env, &plan, &bad_patch_wire, 256));

            // Plain prose and free sibling tool remain accepted under auto.
            assert!(accepts_bytes(&base_compiler, &env, &plan, "All done.", 256));
            let free_wire = format!(
                "<tool_call><function=exec_command><parameter=cmd>{nl}ls -la{nl}</parameter></function></tool_call>"
            );
            assert!(accepts_bytes(&base_compiler, &env, &plan, &free_wire, 256));

            // Anchored regex custom tool accepted on match and rejected on mismatch.
            let id_ok = format!(
                "<tool_call><function=record_id><parameter=input>{nl}ID-42{nl}</parameter></function></tool_call>"
            );
            let id_bad = format!(
                "<tool_call><function=record_id><parameter=input>{nl}ID-abc{nl}</parameter></function></tool_call>"
            );
            assert!(accepts_bytes(&base_compiler, &env, &plan, &id_ok, 256));
            assert!(!accepts_bytes(&base_compiler, &env, &plan, &id_bad, 256));

            // Wildcard regex custom tool forbids wire delimiters inside body.
            let wild_plan = ToolGrammarPlan {
                tools: vec![StrictToolSpec {
                    name: "raw_edit".into(),
                    bare_alias: None,
                    constraint: ToolConstraint::CustomGrammar {
                        syntax: "regex",
                        source: "(?s:.*)",
                    },
                }],
                syntax: Some((ToolParserKind::QwenCoder, wrapping, String::new())),
                dsml_token: None,
                allow_undeclared: false,
                require_call: true,
                single_call: true,
            };
            let wild_ok = format!(
                "<tool_call><function=raw_edit><parameter=input>{nl}line 1\nline 2{nl}</parameter></function></tool_call>"
            );
            let wild_bad = format!(
                "<tool_call><function=raw_edit><parameter=input>{nl}a</parameter>b{nl}</parameter></function></tool_call>"
            );
            assert!(accepts_bytes(&base_compiler, &env, &wild_plan, &wild_ok, 256));
            assert!(!accepts_bytes(&base_compiler, &env, &wild_plan, &wild_bad, 256));
        }

        // 2. DSML (unspaced and spaced) with dedicated DSML control token, including multi-byte BPE token crossing close.
        let dsml_tok = byte_tokenizer_with(&["｜DSML｜", "42</"]);
        let dsml_id = dsml_tok.token_to_id("｜DSML｜").unwrap();
        let merged_id = dsml_tok.token_to_id("42</").unwrap();
        let dsml_compiler =
            GrammarCompiler::new(&dsml_tok, 320, &[256, 257], &[(dsml_id, "｜DSML｜".into())]).unwrap();
        let dsml_validator = dsml_compiler.compile_text("lark", APPLY_PATCH_LARK).unwrap();
        for (sep, block, invoke, param) in [
            ("", "tool_calls", "invoke", "parameter"),
            (" ", " calls", " invoke", " parameter"),
        ] {
            let mut syntax = crate::model::testing::metadata().frontend;
            syntax.reasoning = None;
            syntax.tools = Some(ToolParser {
                kind: ToolParserKind::Dsml,
                wrapping_newlines: 0,
                tag_separator: sep.into(),
                open: String::new(),
                close: String::new(),
                args_marker: String::new(),
                call_id_marker: String::new(),
            });
            let mut out_cfg = OutputConfig {
                syntax,
                control_tokens: vec![(dsml_id, "｜DSML｜".into())],
                content: TaggedConfig {
                    structured: false,
                    start: OutputStart::Content,
                    tools: vec![
                        json!({"type":"function","function":{"name":"exec_command","parameters":{"type":"object"}}}),
                        json!({"type":"function","function":{"name":"apply_patch","parameters":{"type":"object","properties":{"input":{"type":"string"}},"required":["input"]}}}),
                        json!({"type":"function","function":{"name":"record_id","parameters":{"type":"object","properties":{"input":{"type":"string"}},"required":["input"]}}}),
                    ],
                },
                structured_allows_tools: false,
            };
            let env = OutputPipeline::grammar_envelope(&out_cfg).unwrap();
            let plan = ToolGrammarPlan {
                tools: vec![
                    StrictToolSpec {
                        name: "exec_command".into(),
                        bare_alias: None,
                        constraint: ToolConstraint::Free,
                    },
                    StrictToolSpec {
                        name: "apply_patch".into(),
                        bare_alias: None,
                        constraint: ToolConstraint::CustomGrammar {
                            syntax: "lark",
                            source: APPLY_PATCH_LARK,
                        },
                    },
                    StrictToolSpec {
                        name: "record_id".into(),
                        bare_alias: None,
                        constraint: ToolConstraint::CustomGrammar {
                            syntax: "regex",
                            source: "^ID-[0-9]+$",
                        },
                    },
                ],
                syntax: Some((ToolParserKind::Dsml, 0, sep.into())),
                dsml_token: Some((dsml_id, "｜DSML｜".into())),
                allow_undeclared: true,
                require_call: false,
                single_call: false,
            };
            dsml_compiler
                .compile_presented_strict_tools(None, Some(&env), &plan, Some(&mut out_cfg.content))
                .unwrap();

            let encode_dsml = |s: &str| -> Vec<u32> {
                let mut ids = Vec::new();
                for (i, part) in s.split("｜DSML｜").enumerate() {
                    if i > 0 {
                        ids.push(dsml_id);
                    }
                    ids.extend(part.bytes().map(u32::from));
                }
                ids
            };
            let replay = |ids: &[u32]| -> bool {
                let mut rg = dsml_compiler
                    .compile_with_strict_tools(None, Some(&env), &plan)
                    .unwrap();
                for &id in ids {
                    if rg.advance(id).is_err() {
                        return false;
                    }
                }
                rg.advance(256).is_ok()
            };

            let good_patch = format!(
                "<｜DSML｜{block}><｜DSML｜{invoke} name=\"apply_patch\"><｜DSML｜{param} name=\"input\" string=\"true\">{valid_patch_lf}</｜DSML｜{param}></｜DSML｜{invoke}></｜DSML｜{block}>"
            );
            assert!(replay(&encode_dsml(&good_patch)), "dsml sep={sep:?} rejected valid apply_patch");
            let mut pipeline = OutputPipeline::new(out_cfg.clone());
            let mut events = Vec::new();
            for (i, part) in good_patch.split("｜DSML｜").enumerate() {
                if i > 0 {
                    events.extend(pipeline.push(Input::Token(dsml_id)).unwrap());
                    events.extend(pipeline.push(Input::Text("｜DSML｜")).unwrap());
                }
                if !part.is_empty() {
                    events.extend(pipeline.push(Input::Text(part)).unwrap());
                }
            }
            events.extend(pipeline.finish(Termination::Eos).unwrap());
            let args: String = events
                .iter()
                .filter_map(|e| match e {
                    Event::ToolArguments { text, .. } => Some(text.as_str()),
                    _ => None,
                })
                .collect();
            let parsed: Value = serde_json::from_str(&args).unwrap();
            assert_eq!(parsed["input"].as_str().unwrap(), valid_patch_lf);
            dsml_validator.validate(parsed["input"].as_str().unwrap()).unwrap();

            let bad_patch = format!(
                "<｜DSML｜{block}><｜DSML｜{invoke} name=\"apply_patch\"><｜DSML｜{param} name=\"input\" string=\"true\">{invalid_patch}</｜DSML｜{param}></｜DSML｜{invoke}></｜DSML｜{block}>"
            );
            assert!(!replay(&encode_dsml(&bad_patch)));

            let bad_string_flag = format!(
                "<｜DSML｜{block}><｜DSML｜{invoke} name=\"apply_patch\"><｜DSML｜{param} name=\"input\" string=\"false\">{valid_patch}</｜DSML｜{param}></｜DSML｜{invoke}></｜DSML｜{block}>"
            );
            assert!(!replay(&encode_dsml(&bad_string_flag)));

            // Multi-byte token "42</" spanning regex subgrammar exit into DSML close.
            let mut merged_ids = encode_dsml(&format!(
                "<｜DSML｜{block}><｜DSML｜{invoke} name=\"record_id\"><｜DSML｜{param} name=\"input\" string=\"true\">ID-"
            ));
            merged_ids.push(merged_id);
            merged_ids.extend(encode_dsml(&format!(
                "｜DSML｜{param}></｜DSML｜{invoke}></｜DSML｜{block}>"
            )));
            assert!(
                replay(&merged_ids),
                "dsml sep={sep:?} rejected multi-byte token spanning custom regex exit"
            );
        }

        // 3. GlmArgumentTags: apply_patch Lark + regex + delimiter exclusion.
        {
            let mut syntax = crate::model::testing::metadata().frontend;
            syntax.reasoning = None;
            syntax.tools = Some(ToolParser {
                kind: ToolParserKind::GlmArgumentTags,
                wrapping_newlines: 0,
                tag_separator: String::new(),
                open: String::new(),
                close: String::new(),
                args_marker: String::new(),
                call_id_marker: String::new(),
            });
            let mut out_cfg = OutputConfig {
                syntax,
                control_tokens: vec![],
                content: TaggedConfig {
                    structured: false,
                    start: OutputStart::Content,
                    tools: vec![
                        json!({"type":"function","function":{"name":"exec_command","parameters":{"type":"object"}}}),
                        json!({"type":"function","function":{"name":"apply_patch","parameters":{"type":"object","properties":{"input":{"type":"string"}},"required":["input"]}}}),
                        json!({"type":"function","function":{"name":"record_id","parameters":{"type":"object","properties":{"input":{"type":"string"}},"required":["input"]}}}),
                    ],
                },
                structured_allows_tools: false,
            };
            let env = OutputPipeline::grammar_envelope(&out_cfg).unwrap();
            let plan = ToolGrammarPlan {
                tools: vec![
                    StrictToolSpec {
                        name: "exec_command".into(),
                        bare_alias: None,
                        constraint: ToolConstraint::Free,
                    },
                    StrictToolSpec {
                        name: "apply_patch".into(),
                        bare_alias: None,
                        constraint: ToolConstraint::CustomGrammar {
                            syntax: "lark",
                            source: APPLY_PATCH_LARK,
                        },
                    },
                    StrictToolSpec {
                        name: "record_id".into(),
                        bare_alias: None,
                        constraint: ToolConstraint::CustomGrammar {
                            syntax: "regex",
                            source: "ID-[0-9]+",
                        },
                    },
                ],
                syntax: Some((ToolParserKind::GlmArgumentTags, 0, String::new())),
                dsml_token: None,
                allow_undeclared: true,
                require_call: false,
                single_call: false,
            };
            base_compiler
                .compile_presented_strict_tools(None, Some(&env), &plan, Some(&mut out_cfg.content))
                .unwrap();

            let glm_ok = format!(
                "<tool_call>apply_patch<arg_key>input</arg_key><arg_value>{valid_patch_lf}</arg_value></tool_call>"
            );
            let glm_bad = format!(
                "<tool_call>apply_patch<arg_key>input</arg_key><arg_value>{invalid_patch}</arg_value></tool_call>"
            );
            assert!(accepts_bytes(&base_compiler, &env, &plan, &glm_ok, 256));
            assert!(!accepts_bytes(&base_compiler, &env, &plan, &glm_bad, 256));
            assert!(accepts_bytes(
                &base_compiler,
                &env,
                &plan,
                "<tool_call>record_id<arg_key>input</arg_key><arg_value>ID-99</arg_value></tool_call>",
                256
            ));
            assert!(!accepts_bytes(
                &base_compiler,
                &env,
                &plan,
                "<tool_call>record_id<arg_key>input</arg_key><arg_value>ID-xx</arg_value></tool_call>",
                256
            ));

            let mut pipeline = OutputPipeline::new(out_cfg);
            let mut events = pipeline.push(Input::Text(&glm_ok)).unwrap();
            events.extend(pipeline.finish(Termination::Eos).unwrap());
            let args: String = events
                .iter()
                .filter_map(|e| match e {
                    Event::ToolArguments { text, .. } => Some(text.as_str()),
                    _ => None,
                })
                .collect();
            let parsed: Value = serde_json::from_str(&args).unwrap();
            assert_eq!(parsed["input"].as_str().unwrap(), valid_patch_lf);
            patch_validator.validate(parsed["input"].as_str().unwrap()).unwrap();
        }

        // 4. TmlJson: JSON-quoted regex custom tool (including escaped quotes and newlines).
        {
            let tml_tok = byte_tokenizer_with(&CONTROL_MARKERS);
            let controls: Vec<(u32, String)> = CONTROL_MARKERS
                .iter()
                .map(|m| (tml_tok.token_to_id(m).unwrap(), (*m).into()))
                .collect();
            let tml_compiler = GrammarCompiler::new(&tml_tok, 320, &[256, 257], &controls).unwrap();
            let mut syntax = crate::model::testing::metadata().frontend;
            syntax.tools = Some(ToolParser {
                kind: ToolParserKind::TmlJson,
                wrapping_newlines: 0,
                tag_separator: String::new(),
                open: String::new(),
                close: String::new(),
                args_marker: String::new(),
                call_id_marker: String::new(),
            });
            syntax.reasoning = Some(ReasoningParser {
                kind: ReasoningParserKind::ContentHeaders,
                open: "<|content_thinking|>".into(),
                close: "<|end_message|>".into(),
                wrapping_newlines: 0,
                terminal_markers: vec![],
            });
            let out_cfg = OutputConfig {
                syntax,
                control_tokens: controls,
                content: TaggedConfig {
                    structured: false,
                    start: OutputStart::RecipientHeader,
                    tools: vec![
                        json!({"type":"function","function":{"name":"sql_query","parameters":{"type":"object","properties":{"input":{"type":"string"}},"required":["input"]}}}),
                    ],
                },
                structured_allows_tools: false,
            };
            let env = OutputPipeline::grammar_envelope(&out_cfg).unwrap();
            let plan = ToolGrammarPlan {
                tools: vec![StrictToolSpec {
                    name: "sql_query".into(),
                    bare_alias: None,
                    constraint: ToolConstraint::CustomGrammar {
                        syntax: "regex",
                        source: r#"^SELECT "[a-z]+" FROM [a-z]+\nWHERE id=[0-9]+$"#,
                    },
                }],
                syntax: Some((ToolParserKind::TmlJson, 0, String::new())),
                dsml_token: None,
                allow_undeclared: false,
                require_call: true,
                single_call: true,
            };
            let invoke_id = tml_tok.token_to_id("<|content_invoke_tool_json|>").unwrap();
            let end_id = tml_tok.token_to_id("<|end_message|>").unwrap();
            let accepts_tml = |payload: &str| -> bool {
                let mut rg = tml_compiler
                    .compile_with_strict_tools(None, Some(&env), &plan)
                    .unwrap();
                for &b in b"sql_query" {
                    if rg.advance(u32::from(b)).is_err() {
                        return false;
                    }
                }
                if rg.advance(invoke_id).is_err() {
                    return false;
                }
                for &b in payload.as_bytes() {
                    if rg.advance(u32::from(b)).is_err() {
                        return false;
                    }
                }
                rg.advance(end_id).is_ok() && rg.advance(256).is_ok()
            };
            assert!(accepts_tml(
                r#"{"name":"sql_query","args":{"input":"SELECT \"name\" FROM users\nWHERE id=7"}}"#
            ));
            assert!(!accepts_tml(
                r#"{"name":"sql_query","args":{"input":"DROP TABLE users"}}"#
            ));
            assert!(!accepts_tml(
                r#"{"name":"sql_query","args":{"input":"prefix SELECT \"name\" FROM users\nWHERE id=7"}}"#
            ));
        }

        // 5. Invalid custom tool wire identifier is rejected cleanly.
        {
            let mut syntax = crate::model::testing::metadata().frontend;
            syntax.reasoning = None;
            syntax.tools = Some(ToolParser {
                kind: ToolParserKind::QwenCoder,
                wrapping_newlines: 0,
                tag_separator: String::new(),
                open: String::new(),
                close: String::new(),
                args_marker: String::new(),
                call_id_marker: String::new(),
            });
            let out_cfg = OutputConfig {
                syntax,
                control_tokens: vec![],
                content: TaggedConfig {
                    structured: false,
                    start: OutputStart::Content,
                    tools: vec![],
                },
                structured_allows_tools: false,
            };
            let env = OutputPipeline::grammar_envelope(&out_cfg).unwrap();
            let bad_name_plan = ToolGrammarPlan {
                tools: vec![StrictToolSpec {
                    name: "bad\"name".into(),
                    bare_alias: None,
                    constraint: ToolConstraint::CustomGrammar {
                        syntax: "regex",
                        source: "ok",
                    },
                }],
                syntax: Some((ToolParserKind::QwenCoder, 0, String::new())),
                dsml_token: None,
                allow_undeclared: false,
                require_call: true,
                single_call: true,
            };
            assert!(
                base_compiler
                    .compile_presented_strict_tools(None, Some(&env), &bad_name_plan, None)
                    .is_err()
            );
        }
    }

    #[test]
    fn qwen_and_glm_strict_and_custom_grammars_accept_special_tool_call_tokens() {
        let mut tok = byte_tokenizer();
        tok.add_special_tokens([
            tokenizers::AddedToken::from("<tool_call>", true),
            tokenizers::AddedToken::from("</tool_call>", true),
            tokenizers::AddedToken::from("</think>", true),
        ])
        .unwrap();
        let tc_open = tok.token_to_id("<tool_call>").unwrap();
        let tc_close = tok.token_to_id("</tool_call>").unwrap();
        let think_close = tok.token_to_id("</think>").unwrap();
        let compiler = GrammarCompiler::new(
            &tok,
            320,
            &[256, 257],
            &[(think_close, "</think>".into())],
        )
        .unwrap();

        let schema = json!({
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer", "minimum": 1, "maximum": 7}
            },
            "required": ["city", "days"],
            "additionalProperties": false
        });
        let encode_special = |text: &str| -> Vec<u32> {
            let mut ids = Vec::new();
            let mut rest = text;
            while !rest.is_empty() {
                if let Some(after) = rest.strip_prefix("</think>") {
                    ids.push(think_close);
                    rest = after;
                } else if let Some(after) = rest.strip_prefix("<tool_call>") {
                    ids.push(tc_open);
                    rest = after;
                } else if let Some(after) = rest.strip_prefix("</tool_call>") {
                    ids.push(tc_close);
                    rest = after;
                } else {
                    ids.push(u32::from(rest.as_bytes()[0]));
                    rest = &rest[1..];
                }
            }
            ids
        };

        // QwenCoder with wrapping_newlines=1 and reasoning (matching Qwen4-35B-A3B).
        let mut qwen_syntax = crate::model::testing::metadata().frontend;
        qwen_syntax.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::ThinkTags,
            open: "<think>".into(),
            close: "</think>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec!["<tool_call>".into()],
        });
        qwen_syntax.tools = Some(ToolParser {
            kind: ToolParserKind::QwenCoder,
            wrapping_newlines: 1,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        let qwen_cfg = OutputConfig {
            syntax: qwen_syntax,
            control_tokens: vec![(think_close, "</think>".into())],
            content: TaggedConfig {
                structured: false,
                start: OutputStart::Reasoning,
                tools: vec![
                    json!({"type":"function","function":{"name":"get_weather","parameters":schema}}),
                    json!({"type":"function","function":{"name":"record_id","parameters":{"type":"object","properties":{"input":{"type":"string"}},"required":["input"]}}}),
                ],
            },
            structured_allows_tools: false,
        };
        let qwen_env = OutputPipeline::grammar_envelope(&qwen_cfg).unwrap();
        for require_call in [false, true] {
            let plan = ToolGrammarPlan {
                tools: vec![
                    StrictToolSpec {
                        name: "get_weather".into(),
                        bare_alias: None,
                        constraint: ToolConstraint::StrictSchema(&schema),
                    },
                    StrictToolSpec {
                        name: "record_id".into(),
                        bare_alias: None,
                        constraint: ToolConstraint::CustomGrammar {
                            syntax: "lark",
                            source: "start: \"ID-\" /[0-9]+/",
                        },
                    },
                ],
                syntax: Some((ToolParserKind::QwenCoder, 1, String::new())),
                dsml_token: None,
                allow_undeclared: !require_call,
                require_call,
                single_call: false,
            };
            let accepts = |text: &str| -> bool {
                let mut rg = compiler
                    .compile_with_strict_tools(None, Some(&qwen_env), &plan)
                    .unwrap();
                for id in encode_special(text) {
                    if rg.advance(id).is_err() {
                        return false;
                    }
                }
                rg.advance(256).is_ok()
            };
            assert!(
                accepts("Need weather.</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"),
                "qwen special tool_call after </think> rejected (require_call={require_call})"
            );
            assert!(
                accepts("Direct call.<tool_call>\n<function=record_id>\n<parameter=input>\nID-42\n</parameter>\n</function>\n</tool_call>"),
                "qwen special tool_call ending reasoning rejected (require_call={require_call})"
            );
            assert!(
                !accepts("Need weather.</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=days>\n99\n</parameter>\n</function>\n</tool_call>"),
                "qwen out-of-range days must be rejected"
            );
            assert!(
                !accepts("Need id.</think>\n<tool_call>\n<function=record_id>\n<parameter=input>\nBAD\n</parameter>\n</function>\n</tool_call>"),
                "qwen invalid custom grammar must be rejected"
            );
        }

        // GLM with special <tool_call> / </tool_call>.
        let mut glm_syntax = crate::model::testing::metadata().frontend;
        glm_syntax.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::ThinkTags,
            open: "<think>".into(),
            close: "</think>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec![],
        });
        glm_syntax.tools = Some(ToolParser {
            kind: ToolParserKind::GlmArgumentTags,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        let glm_cfg = OutputConfig {
            syntax: glm_syntax,
            control_tokens: vec![(think_close, "</think>".into())],
            content: TaggedConfig {
                structured: false,
                start: OutputStart::Reasoning,
                tools: vec![
                    json!({"type":"function","function":{"name":"get_weather","parameters":schema}}),
                ],
            },
            structured_allows_tools: false,
        };
        let glm_env = OutputPipeline::grammar_envelope(&glm_cfg).unwrap();
        let glm_plan = ToolGrammarPlan {
            tools: vec![StrictToolSpec {
                name: "get_weather".into(),
                bare_alias: None,
                constraint: ToolConstraint::StrictSchema(&schema),
            }],
            syntax: Some((ToolParserKind::GlmArgumentTags, 0, String::new())),
            dsml_token: None,
            allow_undeclared: false,
            require_call: true,
            single_call: true,
        };
        let mut rg = compiler
            .compile_with_strict_tools(None, Some(&glm_env), &glm_plan)
            .unwrap();
        for id in encode_special(
            "Check.</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>",
        ) {
            rg.advance(id).unwrap();
        }
        rg.advance(256).unwrap();
    }

    #[test]
    fn anchored_full_string_regex_preserves_leading_inline_flags_across_alternatives() {
        let anchored = anchored_full_string_regex("(?i)a|b");
        assert_eq!(anchored, r"\A(?:(?i)a|b)\z");

        let tokenizer = crate::grammar::tests::byte_tokenizer();
        let compiler = GrammarCompiler::new(&tokenizer, 288, &[256], &[]).unwrap();
        let schema = json!({ "type": "string", "pattern": anchored });
        for valid in ["\"a\"", "\"A\"", "\"b\"", "\"B\""] {
            let mut rg = compiler.compile_json_schema(&schema).unwrap();
            for b in valid.bytes() {
                rg.advance(u32::from(b)).unwrap();
            }
            rg.advance(256).unwrap();
        }
        for invalid in ["\"c\"", "\"ab\""] {
            let mut rg = compiler.compile_json_schema(&schema).unwrap();
            let mut rejected = false;
            for b in invalid.bytes() {
                if rg.advance(u32::from(b)).is_err() {
                    rejected = true;
                    break;
                }
            }
            if !rejected {
                rejected = rg.advance(256).is_err();
            }
            assert!(rejected, "{invalid} should be rejected");
        }

        // Scoped flag group (?i:a)|b must remain scoped to the first branch only.
        let scoped = anchored_full_string_regex("(?i:a)|b");
        assert_eq!(scoped, r"\A(?:(?i:a)|b)\z");
        let scoped_schema = json!({ "type": "string", "pattern": scoped });
        let mut rg = compiler.compile_json_schema(&scoped_schema).unwrap();
        rg.advance(u32::from(b'"')).unwrap();
        assert!(rg.allows(u32::from(b'A')));
        assert!(rg.allows(u32::from(b'b')));
        assert!(!rg.allows(u32::from(b'B')));
    }

    #[test]
    fn anchored_full_string_regex_handles_leading_closing_bracket_in_char_class() {
        assert_eq!(anchored_full_string_regex("[]|]"), r"\A(?:[]|])\z");
        assert_eq!(anchored_full_string_regex("[^]|]"), r"\A(?:[^]|])\z");
        assert_eq!(anchored_full_string_regex("[^^]|b"), r"\A(?:[^^]|b)\z");
        assert_eq!(anchored_full_string_regex(r"[\]]|b"), r"\A(?:[\]]|b)\z");

        let tokenizer = crate::grammar::tests::byte_tokenizer();
        let compiler = GrammarCompiler::new(&tokenizer, 288, &[256], &[]).unwrap();

        let positive = json!({ "type": "string", "pattern": anchored_full_string_regex("[]|]") });
        for valid in ["\"]\"", "\"|\""] {
            let mut rg = compiler.compile_json_schema(&positive).unwrap();
            for b in valid.bytes() {
                rg.advance(u32::from(b)).unwrap();
            }
            rg.advance(256).unwrap();
        }
        let mut rg = compiler.compile_json_schema(&positive).unwrap();
        rg.advance(u32::from(b'"')).unwrap();
        assert!(!rg.allows(u32::from(b'a')));

        let negated = json!({ "type": "string", "pattern": anchored_full_string_regex("[^]|]") });
        let mut rg = compiler.compile_json_schema(&negated).unwrap();
        rg.advance(u32::from(b'"')).unwrap();
        assert!(rg.allows(u32::from(b'a')));
        assert!(!rg.allows(u32::from(b']')));
        assert!(!rg.allows(u32::from(b'|')));
    }

    #[test]
    fn unanchored_regex_preserves_inline_flags_and_respects_multiline() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let accepts = |pat: &str, input: &str| {
            compiler
                .compile_text("regex", &unanchored_regex(pat))
                .unwrap_or_else(|e| panic!("pattern {pat:?} failed to compile: {e}"))
                .validate(input)
                .is_ok()
        };

        for (pat, yes, no) in [
            ("(?i)^foo$", &["foo", "FOO"][..], &["xfoo", "fooy"][..]),
            ("(?i)foo|bar", &["xFOOy", "xBARy"], &["baz"]),
            ("(?i)(?s)a.b|c", &["xA\nBy", "xCy"], &["d"]),
            ("(?i-s)^a.b$", &["AxB"], &["A\nB", "xAxB"]),
            ("(?-s)a.b", &["p\naxb\nq"], &["a\nb"]),
            ("(?i:foo)|bar", &["xFOOy", "xbary"], &["xBARy"]),
            ("a|(?i)^b$", &["xay", "b", "B"], &["xb", "by"]),
            ("(?i)a|(?-i)^b$", &["xAy", "b"], &["B", "xb"]),
            ("a|(?i)b|c", &["a", "b", "B", "c", "C", "xCy"], &["A", "d"]),
            ("(?i)a|(?-i)b|c", &["a", "A", "b", "c"], &["B", "C"]),
            (
                "^(?i)foo|bar",
                &["foo", "FOO", "FOOx", "BAR", "xBAR"],
                &["xFOO"],
            ),
            ("foo(?i)bar|baz", &["fooBAR", "BAZ", "xBAZy"], &["FOObar"]),
            ("a|(?s)b|c.d", &["a", "b", "c\nd", "xc\ndy"], &["e"]),
            ("^(?i)foo$", &["foo", "FOO"], &["xfoo", "fooy"]),
            ("^(?i)^foo$", &["foo", "FOO"], &["xfoo", "fooy"]),
            (r"(?m)\Afoo\z", &["foo"], &["xfoo", "fooy"]),
            ("(?m:foo)$", &["xfoo"], &["fooy"]),
            ("((?m)foo)$", &["xfoo"], &["fooy"]),
            ("(?m)a|(?-m)^b$", &["xay", "b"], &["xb", "by"]),
            ("(?m)a|(?-m)b|^c$", &["xay", "xby", "c"], &["xc", "cy"]),
            ("(?m)(?-m)^foo$", &["foo"], &["xfoo"]),
            (r"(?m)foo\$", &["xfoo$y"], &["xfooy"]),
            // Trailing standalone inline flags after `$` preserve pre-flag multiline state
            // while carrying the updated flag state into subsequent branches.
            ("foo$(?i)", &["foo", "xfoo"], &["FOO", "fooy"]),
            ("foo$(?i)|bar", &["xfoo", "BAR", "xBARy"], &["FOO", "fooy"]),
            ("(?i)foo$(?-i)|bar", &["xFOO", "xbar"], &["FOOy", "BAR"]),
            (
                "(?i)^foo$(?-i)|bar",
                &["FOO", "xbar"],
                &["xFOO", "FOOy", "BAR"],
            ),
            ("^foo$(?m)|bar", &["foo", "bar", "xbary"], &["xfoo", "fooy"]),
            (r"foo\(\?i\)|bar", &["xfoo(?i)y", "xbar"], &["BAR"]),
            (r"foo\\(?i)|bar", &[r"xfoo\y", "xBARy"], &[r"FOO\"]),
            (r"foo\$(?i)|bar", &["xfoo$y", "xBARy"], &["foo"]),
            (r"foo\\$(?i)|bar", &[r"xfoo\", "xBARy"], &[r"foo\y"]),
            // Non-unicode mode: injected `(?su:.*)` padding stays valid UTF-8.
            ("(?-u)foo", &["foo", "xfooy", "\nfoo\n"], &["bar"]),
            ("(?-u)[a-z]+", &["abc", "1abc2"], &["123"]),
            ("(?-u)foo|bar", &["xfooy", "xbary"], &["baz"]),
            ("(?-u)", &["", "abc", "\n"], &[]),
            // Empty / flags-only and multi-byte UTF-8 patterns.
            ("(?i)", &["", "abc"], &[]),
            ("(?i)^$", &[""], &["a"]),
            ("", &["", "abc", "\n"], &[]),
            ("^日本語$", &["日本語"], &["a日本語", "日本語b"]),
            ("[日本語|a]", &["日", "本", "語", "|", "a", "x語y"], &["b"]),
            ("(?i)^café$", &["café", "CAFÉ"], &["xcafé", "caféy"]),
        ] {
            for s in yes {
                assert!(accepts(pat, s), "{pat:?} should accept {s:?}");
            }
            for s in no {
                assert!(!accepts(pat, s), "{pat:?} should reject {s:?}");
            }
        }

        // Multiline `^`/`$` are line anchors (StartLF/EndLF), not string anchors.
        // Do not strip them silently into string anchors; let derivre reject them.
        for unsupported in [
            "(?m)^foo$",
            "foo(?m)$",
            "foo(?m)$(?-m)",
            "^foo$(?m)$",
            "a|(?m)^b$",
            "a|(?m)b|^c$",
            "^foo$(?m)|^bar$",
            "(?-)^foo$",
            "(?--i)^foo$",
            "(?i-)^foo$",
            "(?ii)foo",
            "(?m-m)^foo$",
            "(?-ii)foo",
            "foo(?ii)$",
            "foo$(?ii)",
            "a|(?ii)b",
        ] {
            assert!(
                compiler
                    .compile_text("regex", &unanchored_regex(unsupported))
                    .is_err(),
                "unanchored_regex({unsupported:?}) must be rejected by derivre"
            );
        }

        // Verify anchored_full_string_regex through compile_json_schema (real caller path).
        let accepts_anchored = |pat: &str, input: &str| {
            let schema = json!({ "type": "string", "pattern": anchored_full_string_regex(pat) });
            let mut rg = compiler
                .compile_json_schema(&schema)
                .unwrap_or_else(|e| panic!("anchored {pat:?} failed to compile: {e}"));
            let quoted = serde_json::to_string(input).unwrap();
            quoted
                .bytes()
                .map(u32::from)
                .chain([256])
                .all(|t| rg.advance(t).is_ok())
        };
        for unsupported in ["(?m)^foo$", "a|(?m)b|^c$", "foo(?m)$"] {
            let schema =
                json!({ "type": "string", "pattern": anchored_full_string_regex(unsupported) });
            assert!(
                compiler.compile_json_schema(&schema).is_err(),
                "anchored_full_string_regex({unsupported:?}) must be rejected by derivre"
            );
        }
        for (pat, yes, no) in [
            (
                "a|(?i)b|c",
                &["a", "b", "B", "c", "C"][..],
                &["A", "ab"][..],
            ),
            ("(?m)a|(?-m)b|^c$", &["a", "b", "c"], &["xc", "cy"]),
            ("foo$(?i)", &["foo"], &["FOO", "xfoo", "fooy"]),
            ("foo$(?i)|bar", &["foo", "bar", "BAR"], &["FOO", "xfoo"]),
            ("^[A-[]|a$", &["A", "[", "a"], &["b", "Aa"]),
            ("(?:^foo$)", &["foo"], &["xfoo", "fooy"]),
            ("(?-u)foo", &["foo"], &["xfoo", "fooy"]),
        ] {
            for s in yes {
                assert!(accepts_anchored(pat, s), "anchored {pat:?} on {s:?}");
            }
            for s in no {
                assert!(!accepts_anchored(pat, s), "anchored {pat:?} on {s:?}");
            }
        }
    }

    #[test]
    fn regex_lowering_handles_char_classes_anchors_and_escapes() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let accepts_unanchored = |pat: &str, input: &str| {
            compiler
                .compile_text("regex", &unanchored_regex(pat))
                .unwrap_or_else(|e| panic!("unanchored {pat:?} failed to compile: {e}"))
                .validate(input)
                .is_ok()
        };
        let accepts_anchored = |pat: &str, input: &str| {
            let schema = json!({ "type": "string", "pattern": anchored_full_string_regex(pat) });
            let mut rg = compiler
                .compile_json_schema(&schema)
                .unwrap_or_else(|e| panic!("anchored {pat:?} failed to compile: {e}"));
            let quoted = serde_json::to_string(input).unwrap();
            quoted
                .bytes()
                .map(u32::from)
                .chain([256])
                .all(|t| rg.advance(t).is_ok())
        };

        // Character classes: leading `]`, escapes, POSIX classes, range endpoints
        // ending in `[`, and nested set ops (`&&`, `--`, `~~`).
        for (pat, yes, no) in [
            ("[]|a]", &["]", "|", "a"][..], &["b"][..]),
            ("[^]|a]", &["b"], &["]", "|", "a"]),
            ("[a|b]", &["a", "|", "b"], &["c"]),
            (r"[\]|a]", &["]", "|", "a"], &["b"]),
            (r"[\[]|a", &["[", "a"], &["b"]),
            ("[[:alpha:]|]", &["A", "z", "|"], &["5"]),
            ("[[:^alpha:]|]", &["5", "|"], &["a"]),
            ("[a-z&&[^c|d]]", &["a", "b", "e"], &["c", "|", "d"]),
            ("[A-[]", &["A", "Z", "["], &["a", "]"]),
            ("[A-[|b]", &["A", "[", "|", "b"], &["a", "]"]),
            ("[a--[|]]", &["a"], &["|", "b"]),
            ("[a-z--[|]]", &["a", "z"], &["|", "0"]),
            ("[a-z~~[|]]", &["a", "|"], &["0"]),
            ("[a-z-[|]]", &["a", "-", "|"], &["0"]),
            (r"[ -\--[|]]", &[" ", "-", "|"], &["a"]),
            ("[-[|]]", &["-", "|"], &["a"]),
            ("[--[|]]", &["-", "|"], &["a"]),
            ("[]-[|]]", &["]", "-", "|"], &["a"]),
            ("[a--[b]]|c", &["a", "c"], &["b", "d"]),
            ("[[a-z]--[aeiou]]|b", &["b", "c", "z"], &["a", "e"]),
            ("[A---]|b", &["A", "b"], &["-", "c"]),
            (
                r"[A-\x5a-[a]|b]",
                &["A", "Z", "-", "a", "|", "b"],
                &["(", ")", "?", "s", "u", ":", ".", "*"],
            ),
            (
                r"[A-\x{5a}-[a]|b]",
                &["A", "Z", "-", "a", "|", "b"],
                &["(", ")", "?", "s", "u", ":", ".", "*"],
            ),
            (
                r"[A-\u005a-[a]|b]",
                &["A", "Z", "-", "a", "|", "b"],
                &["(", ")", "?", "s", "u", ":", ".", "*"],
            ),
            (
                r"[A-\U0000005a-[a]|b]",
                &["A", "Z", "-", "a", "|", "b"],
                &["(", ")", "?", "s", "u", ":", ".", "*"],
            ),
        ] {
            for s in yes {
                assert!(accepts_unanchored(pat, s), "unanchored {pat:?} on {s:?}");
                assert!(accepts_anchored(pat, s), "anchored {pat:?} on {s:?}");
            }
            for s in no {
                assert!(!accepts_unanchored(pat, s), "unanchored {pat:?} on {s:?}");
                assert!(!accepts_anchored(pat, s), "anchored {pat:?} on {s:?}");
            }
        }

        // Unescaped `[` as a character-class range upper bound with anchors and `|`.
        for (pat, yes, no) in [
            (
                "^[A-[]|a",
                &["A", "[x", "a", "xa", "ax"][..],
                &["xA", "x["][..],
            ),
            ("[A-[]$", &["A", "xA", "x["], &["Ax", "[x"]),
            ("^[A-[]|a$", &["A", "[x", "a", "xa"], &["xA", "ax"]),
            ("[^A-[]$", &["a", "xa", "Aa"], &["A", "aA", "a["]),
            (r"[\--[]$", &["-", "x-", "xA", "x["], &["-x", "[x"]),
            ("[-A-[]$", &["-", "x-", "xA", "x["], &["-x", "[x"]),
            ("[]-A-[]$", &["]", "x]", "x-", "x["], &["]x", "[x"]),
            ("[ -&&-[]$", &[" ", "x&", "x["], &["[x", "ax"]),
            ("[a--[b]]|c$", &["a", "xay", "c", "xc"], &["b", "cx"]),
            (
                "[[a-z]--[aeiou]]|a$",
                &["c", "xcy", "a", "ea"],
                &["e", "ae", "ei"],
            ),
            (
                r"^[A-\x5a-[a](]foo|bar",
                &["Afoo", "Afoox", "afoo", "(foo", "bar", "xbar"],
                &["xAfoo", "x(foo"],
            ),
            (
                r"[A-\x5a-[a](]foo$",
                &["Afoo", "xAfoo", "x(foo"],
                &["Afoox", "(foox"],
            ),
            (r"[\x5a-[]$", &["Z", "xZ", "x["], &["Zx", "[x"]),
            (r"[\x{5a}-[]$", &["Z", "xZ", "x["], &["Zx", "[x"]),
            ("(?<a[>foo)$", &["foo", "xfoo"], &["foox"]),
            ("(?P<a[>foo)$", &["foo", "xfoo"], &["foox"]),
            ("((?<a[>foo))$", &["foo", "xfoo"], &["foox"]),
            (
                "^(?<a[>foo)|bar",
                &["foo", "foox", "bar", "xbar"],
                &["xfoo"],
            ),
        ] {
            for s in yes {
                assert!(accepts_unanchored(pat, s), "unanchored {pat:?} on {s:?}");
            }
            for s in no {
                assert!(!accepts_unanchored(pat, s), "unanchored {pat:?} on {s:?}");
            }
        }

        // Invalid range (`a` > `[`) or unclosed nested class after leading `-`/`]`
        // must be rejected by derivre in both unanchored and anchored lowering.
        for invalid in ["[a-[]$", "[a-[|b]", "[-[]$", "[--[]$", "[^-[]$", "[]-[]$"] {
            assert!(
                compiler
                    .compile_text("regex", &unanchored_regex(invalid))
                    .is_err(),
                "unanchored_regex({invalid:?}) must be rejected by derivre"
            );
            let schema =
                json!({ "type": "string", "pattern": anchored_full_string_regex(invalid) });
            assert!(
                compiler.compile_json_schema(&schema).is_err(),
                "anchored_full_string_regex({invalid:?}) must be rejected by derivre"
            );
        }

        // Anchors, repeated/mixed anchors, empty branches, and escaped metacharacters.
        for (pat, yes, no) in [
            (r"\Afoo\z", &["foo"][..], &["xfoo", "fooy"][..]),
            (r"\Afoo", &["foo", "fooy"], &["xfoo"]),
            (r"foo\z", &["foo", "xfoo"], &["fooy"]),
            ("^^foo$$", &["foo"], &["xfoo", "fooy"]),
            (r"\A^foo$\z", &["foo"], &["xfoo", "fooy"]),
            ("^$", &[""], &["a"]),
            (r"\A\z", &[""], &["a"]),
            ("|foo", &["", "x", "foo"], &[]),
            ("foo|", &["", "x", "foo"], &[]),
            ("^|foo$", &["", "x", "foo"], &[]),
            ("^foo|bar$", &["foox", "xbar"], &["xfoox", "bary"]),
            (r"\^", &["a^b"], &["ab"]),
            (r"\$", &["a$b"], &["ab"]),
            (r"\\$", &[r"a\"], &[r"\a"]),
            (r"\\A", &[r"x\Ay"], &["xAy"]),
            (r"\\z", &[r"x\zy"], &["xzy"]),
            (r"\\\z", &[r"x\"], &[r"\x"]),
            (r"foo\$$", &["xfoo$"], &["foo$y"]),
            (r"foo\\$$", &[r"xfoo\"], &[r"foo\y"]),
            (r"a\|b", &["xa|by"], &["xay"]),
            (r"\[|a", &["x[y", "xay"], &["xyz"]),
            (r"\]|a", &["x]y", "xay"], &["xyz"]),
            (r"\(|a", &["x(y", "xay"], &["xyz"]),
            (r"\)|a", &["x)y", "xay"], &["xyz"]),
        ] {
            for s in yes {
                assert!(accepts_unanchored(pat, s), "unanchored {pat:?} on {s:?}");
            }
            for s in no {
                assert!(!accepts_unanchored(pat, s), "unanchored {pat:?} on {s:?}");
            }
        }

        // Empty alternatives in anchored full-string mode match "" or the other branch.
        for pat in ["|foo", "foo|"] {
            assert!(accepts_anchored(pat, ""));
            assert!(accepts_anchored(pat, "foo"));
            assert!(!accepts_anchored(pat, "x"));
        }
        assert!(accepts_anchored(r"foo\\$$", r"foo\"));
        assert!(!accepts_anchored(r"foo\\$$", r"foo\$"));
        // Escaped backslash before `^` leaves an unescaped mid-pattern `^`, which derivre rejects.
        assert!(
            compiler
                .compile_text("regex", &unanchored_regex(r"\\^"))
                .is_err()
        );
    }

    #[test]
    fn lower_raw_string_with_close_expr_enforces_unanchored_regex_lowering() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let test_pattern = |pattern: &str, cases: &[(&str, bool)]| {
            let schema = json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["v"],
                "properties": { "v": { "type": "string", "pattern": pattern } }
            });
            validate_strict_tool_schema(&compiler, "weather", &schema).unwrap();
            let env =
                OutputPipeline::grammar_envelope(&qwen_special_config(&schema, 0, false)).unwrap();
            let plan = qwen_special_plan(&schema, 0, false, true);
            let grammar = compiler
                .compile_with_strict_tools(None, Some(&env), &plan)
                .unwrap();
            for &(value, valid) in cases {
                let text = format!(
                    "<tool_call><function=weather><parameter=v>{value}</parameter></function></tool_call>"
                );
                let mut rg = grammar.clone();
                let accepted = text
                    .bytes()
                    .map(u32::from)
                    .chain([256])
                    .all(|t| rg.advance(t).is_ok());
                assert_eq!(accepted, valid, "pattern={pattern:?} value={value:?}");
            }
        };

        test_pattern(
            "(?i)^yes|no$",
            &[
                ("YESx", true),
                ("xNO", true),
                ("xYESx", false),
                ("NOx", false),
            ],
        );
        test_pattern("a|(?i)b|c", &[("C", true), ("xCy", true), ("A", false)]);
        test_pattern("(?-u)foo", &[("xfooy", true), ("bar", false)]);
        test_pattern(
            r"\A[a-z]+\z",
            &[("abc", true), ("1abc", false), ("abc1", false)],
        );
        test_pattern(
            "[]|a]",
            &[("]", true), ("|", true), ("a", true), ("z", false)],
        );
        test_pattern(
            "^[A-[]|a",
            &[
                ("A", true),
                ("[x", true),
                ("a", true),
                ("xa", true),
                ("xA", false),
                ("x[", false),
            ],
        );
        test_pattern(
            "[A-[]$",
            &[("x[", true), ("xA", true), ("[x", false), ("Ax", false)],
        );
        test_pattern(
            "^[A-[]|a$",
            &[("[x", true), ("xa", true), ("xA", false), ("ax", false)],
        );
        test_pattern(
            "[a--[|]]",
            &[("a", true), ("xay", true), ("|", false), ("b", false)],
        );

        let multiline_schema = json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["v"],
            "properties": { "v": { "type": "string", "pattern": "(?m)^foo$" } }
        });
        assert!(validate_strict_tool_schema(&compiler, "weather", &multiline_schema).is_err());
    }

    #[test]
    fn delimited_args_strict_tools_enforce_required_auto_single_and_schema() {
        use crate::output::tagged::OutputStart;
        let mut tokenizer = crate::grammar::tests::byte_tokenizer();
        tokenizer
            .add_special_tokens(
                ["[TOOL_CALLS]", "[ARGS]", "[CALL_ID]"]
                    .map(|t| tokenizers::AddedToken::from(t, true)),
            )
            .unwrap();
        tokenizer
            .add_tokens(["[THINK]", "[/THINK]"].map(|t| tokenizers::AddedToken::from(t, false)))
            .unwrap();
        let tok = |s: &str| tokenizer.token_to_id(s).unwrap();
        let think_open = tok("[THINK]");
        let think_close = tok("[/THINK]");
        let tool_calls = tok("[TOOL_CALLS]");
        let args = tok("[ARGS]");
        let delimiters = vec![
            (think_open, "[THINK]".to_owned()),
            (think_close, "[/THINK]".to_owned()),
        ];
        let vocab = tokenizer.get_vocab_size(true);
        let compiler = GrammarCompiler::new(&tokenizer, vocab, &[256], &delimiters).unwrap();
        let schema = json!({
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": false
        });
        let envelope = OutputEnvelope {
            recipient: None,
            delimited_args: Some(crate::grammar::DelimitedArgsEnvelope {
                start: OutputStart::Content,
                call_open: "[TOOL_CALLS]".into(),
                args_marker: "[ARGS]".into(),
                call_id_marker: Some("[CALL_ID]".into()),
                reasoning_open: Some("[THINK]".into()),
                reasoning_close: Some("[/THINK]".into()),
                tools: vec!["weather".into()],
            }),
            reasoning_end: Some("[/THINK]".into()),
            tool: None,
            function: None,
            tool_ends_reasoning: false,
            tool_body_start: false,
            response: None,
            message_close: None,
        };
        let bytes = |s: &str| s.bytes().map(u32::from).collect::<Vec<_>>();
        let compile = |require_call: bool, single_call: bool| {
            let plan = ToolGrammarPlan {
                tools: vec![StrictToolSpec {
                    name: "weather".into(),
                    bare_alias: None,
                    constraint: ToolConstraint::StrictSchema(&schema),
                }],
                syntax: Some((ToolParserKind::DelimitedArgsJson, 0, String::new())),
                dsml_token: None,
                allow_undeclared: !require_call,
                require_call,
                single_call,
            };
            compiler
                .compile_presented_strict_tools(None, Some(&envelope), &plan, None)
                .unwrap()
        };
        let accepts = |mut g: RequestGrammar, tokens: &[u32]| {
            tokens.iter().all(|&id| g.advance(id).is_ok()) && g.advance(256).is_ok()
        };

        let mut valid_call = vec![tool_calls];
        valid_call.extend(bytes("weather"));
        valid_call.push(args);
        valid_call.extend(bytes("{\"city\":\"Paris\"}"));

        let mut invalid_call = vec![tool_calls];
        invalid_call.extend(bytes("weather"));
        invalid_call.push(args);
        invalid_call.extend(bytes("{\"city\":123}"));

        let mut two_calls = valid_call.clone();
        two_calls.extend_from_slice(&valid_call);

        // Required single call accepts one valid call, rejects plain text, invalid args, and parallel calls.
        assert!(accepts(compile(true, true), &valid_call));
        assert!(!accepts(compile(true, true), &bytes("plain answer")));
        assert!(!accepts(compile(true, true), &invalid_call));
        assert!(!accepts(compile(true, true), &two_calls));

        // Parallel calls accepted when single_call=false.
        assert!(accepts(compile(true, false), &two_calls));

        // Auto permits prose before calls without relaxing the argument schema.
        let mut auto_text = vec![think_open];
        auto_text.extend(bytes("thinking"));
        auto_text.push(think_close);
        auto_text.extend(bytes("No tool needed."));
        assert!(accepts(compile(false, false), &auto_text));
        assert!(accepts(compile(false, false), &valid_call));
        assert!(!accepts(compile(false, false), &invalid_call));
        let mut prefaced = bytes("Checking now. ");
        prefaced.extend_from_slice(&valid_call);
        assert!(accepts(compile(false, true), &prefaced));
        assert!(!accepts(compile(true, true), &prefaced));
        prefaced.extend_from_slice(&valid_call);
        assert!(!accepts(compile(false, true), &prefaced));

        // Auto with a Lark answer grammar permits grammar-valid prose before strict tool calls
        // (and tool-only turns even when the Lark grammar requires nonempty text) while still
        // enforcing both the Lark prose constraint and the strict tool argument schema.
        let compile_with_answer =
            |answer: AnswerConstraint<'_>, require_call: bool, single_call: bool| {
                let plan = ToolGrammarPlan {
                    tools: vec![StrictToolSpec {
                        name: "weather".into(),
                        bare_alias: None,
                        constraint: ToolConstraint::StrictSchema(&schema),
                    }],
                    syntax: Some((ToolParserKind::DelimitedArgsJson, 0, String::new())),
                    dsml_token: None,
                    allow_undeclared: !require_call,
                    require_call,
                    single_call,
                };
                compiler
                    .compile_presented_strict_tools(Some(answer), Some(&envelope), &plan, None)
                    .unwrap()
            };

        let mut lark_prefaced = bytes("Checking weather now. ");
        lark_prefaced.extend_from_slice(&valid_call);
        let mut lark_prefaced_two = lark_prefaced.clone();
        lark_prefaced_two.extend_from_slice(&valid_call);
        let mut lark_prefaced_bad_args = bytes("Checking weather now. ");
        lark_prefaced_bad_args.extend_from_slice(&invalid_call);
        let mut lark_bad_prose_then_call = bytes("Checking 123. ");
        lark_bad_prose_then_call.extend_from_slice(&valid_call);

        let any_lark = "start: /(.|\\n)*/";
        assert!(accepts(compile_with_answer(AnswerConstraint::Lark(any_lark), false, false), &lark_prefaced));
        assert!(accepts(compile_with_answer(AnswerConstraint::Lark(any_lark), false, false), &lark_prefaced_two));
        assert!(!accepts(compile_with_answer(AnswerConstraint::Lark(any_lark), false, true), &lark_prefaced_two));
        assert!(accepts(compile_with_answer(AnswerConstraint::Lark(any_lark), false, true), &lark_prefaced));
        assert!(accepts(compile_with_answer(AnswerConstraint::Lark(any_lark), false, false), &valid_call));
        assert!(accepts(compile_with_answer(AnswerConstraint::Lark(any_lark), false, false), &auto_text));
        assert!(!accepts(compile_with_answer(AnswerConstraint::Lark(any_lark), false, false), &lark_prefaced_bad_args));
        assert!(!accepts(compile_with_answer(AnswerConstraint::Lark(any_lark), true, false), &lark_prefaced));

        let alpha_lark = "start: /[A-Za-z .]+/";
        assert!(accepts(compile_with_answer(AnswerConstraint::Lark(alpha_lark), false, false), &lark_prefaced));
        assert!(accepts(compile_with_answer(AnswerConstraint::Lark(alpha_lark), false, false), &valid_call));
        assert!(!accepts(compile_with_answer(AnswerConstraint::Lark(alpha_lark), false, false), &lark_bad_prose_then_call));

        // JSON schema answers remain terminal and still reject trailing tool calls.
        let answer_schema = json!({
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": false
        });
        let mut json_then_call = bytes("{\"ok\":true}");
        json_then_call.extend_from_slice(&valid_call);
        assert!(!accepts(
            compile_with_answer(AnswerConstraint::Json(&answer_schema), false, false),
            &json_then_call,
        ));
    }

    const EXEC_LARK: &str = r"start: /[\s\S]+/";
    const CODEX_EXEC_LARK: &str = r#"start: pragma_source | plain_source
pragma_source: PRAGMA_LINE NEWLINE SOURCE
plain_source: SOURCE
PRAGMA_LINE: /[ \t]*\/\/ @exec:[^\r\n]*/
NEWLINE: /\r?\n/
SOURCE: /[\s\S]+/
"#;

    fn dsml_custom_setup(
        dsml_id: u32,
        sep: &'static str,
        tool: &'static str,
        syntax: &'static str,
        source: &'static str,
        single_call: bool,
        allow_undeclared: bool,
    ) -> (OutputConfig, OutputEnvelope, ToolGrammarPlan<'static>) {
        let mut syntax_cfg = crate::model::testing::metadata().frontend;
        syntax_cfg.reasoning = None;
        syntax_cfg.tools = Some(ToolParser {
            kind: ToolParserKind::Dsml,
            wrapping_newlines: 0,
            tag_separator: sep.into(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        let out_cfg = OutputConfig {
            syntax: syntax_cfg,
            control_tokens: vec![(dsml_id, "｜DSML｜".into())],
            content: TaggedConfig {
                structured: false,
                start: OutputStart::Content,
                tools: vec![json!({"type":"function","function":{"name":tool}})],
            },
            structured_allows_tools: false,
        };
        let env = OutputPipeline::grammar_envelope(&out_cfg).unwrap();
        let plan = ToolGrammarPlan {
            tools: vec![StrictToolSpec {
                name: tool.into(),
                bare_alias: None,
                constraint: ToolConstraint::CustomGrammar { syntax, source },
            }],
            syntax: Some((ToolParserKind::Dsml, 0, sep.into())),
            dsml_token: Some((dsml_id, "｜DSML｜".into())),
            allow_undeclared,
            require_call: false,
            single_call,
        };
        (out_cfg, env, plan)
    }

    fn qwen_custom_setup(
        wrapping: usize,
        tool: &'static str,
        syntax: &'static str,
        source: &'static str,
        allow_undeclared: bool,
        require_call: bool,
        single_call: bool,
    ) -> (OutputConfig, OutputEnvelope, ToolGrammarPlan<'static>) {
        let mut syntax_cfg = crate::model::testing::metadata().frontend;
        syntax_cfg.reasoning = None;
        syntax_cfg.tools = Some(ToolParser {
            kind: ToolParserKind::QwenCoder,
            wrapping_newlines: wrapping as u32,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        let out_cfg = OutputConfig {
            syntax: syntax_cfg,
            control_tokens: vec![],
            content: TaggedConfig {
                structured: false,
                start: OutputStart::Content,
                tools: vec![json!({"type":"function","function":{"name":tool}})],
            },
            structured_allows_tools: false,
        };
        let env = OutputPipeline::grammar_envelope(&out_cfg).unwrap();
        let plan = ToolGrammarPlan {
            tools: vec![StrictToolSpec {
                name: tool.into(),
                bare_alias: None,
                constraint: ToolConstraint::CustomGrammar { syntax, source },
            }],
            syntax: Some((ToolParserKind::QwenCoder, wrapping, String::new())),
            dsml_token: None,
            allow_undeclared,
            require_call,
            single_call,
        };
        (out_cfg, env, plan)
    }

    fn glm_custom_setup(
        tool: &'static str,
        syntax: &'static str,
        source: &'static str,
        allow_undeclared: bool,
        require_call: bool,
        single_call: bool,
    ) -> (OutputConfig, OutputEnvelope, ToolGrammarPlan<'static>) {
        let mut syntax_cfg = crate::model::testing::metadata().frontend;
        syntax_cfg.reasoning = None;
        syntax_cfg.tools = Some(ToolParser {
            kind: ToolParserKind::GlmArgumentTags,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        let out_cfg = OutputConfig {
            syntax: syntax_cfg,
            control_tokens: vec![],
            content: TaggedConfig {
                structured: false,
                start: OutputStart::Content,
                tools: vec![json!({"type":"function","function":{"name":tool}})],
            },
            structured_allows_tools: false,
        };
        let env = OutputPipeline::grammar_envelope(&out_cfg).unwrap();
        let plan = ToolGrammarPlan {
            tools: vec![StrictToolSpec {
                name: tool.into(),
                bare_alias: None,
                constraint: ToolConstraint::CustomGrammar { syntax, source },
            }],
            syntax: Some((ToolParserKind::GlmArgumentTags, 0, String::new())),
            dsml_token: None,
            allow_undeclared,
            require_call,
            single_call,
        };
        (out_cfg, env, plan)
    }

    fn dsml_wire(sep: &str, tool: &str, body: &str) -> String {
        let block = if sep.is_empty() { "tool_calls" } else { " calls" };
        let invoke = if sep.is_empty() { "invoke" } else { " invoke" };
        let param = if sep.is_empty() { "parameter" } else { " parameter" };
        format!(
            "<｜DSML｜{block}><｜DSML｜{invoke} name=\"{tool}\"><｜DSML｜{param} name=\"input\" string=\"true\">{body}</｜DSML｜{param}></｜DSML｜{invoke}></｜DSML｜{block}>"
        )
    }

    fn dsml_close_block(sep: &str) -> String {
        let block = if sep.is_empty() { "tool_calls" } else { " calls" };
        format!("</｜DSML｜{block}>")
    }

    fn encode_dsml_text(text: &str, dsml_id: u32, extra: Option<(u32, &str)>) -> Vec<u32> {
        let marker = "｜DSML｜";
        let mut ids = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let dsml_at = rest.find(marker);
            let extra_at = extra.and_then(|(_, spelling)| rest.find(spelling));
            let next = match (dsml_at, extra_at) {
                (Some(a), Some(b)) if b < a => Some((b, false)),
                (Some(a), _) => Some((a, true)),
                (None, Some(b)) => Some((b, false)),
                (None, None) => None,
            };
            match next {
                Some((at, is_dsml)) => {
                    if at > 0 {
                        ids.extend(rest[..at].bytes().map(u32::from));
                    }
                    if is_dsml {
                        ids.push(dsml_id);
                        rest = &rest[at + marker.len()..];
                    } else {
                        let (id, spelling) = extra.unwrap();
                        ids.push(id);
                        rest = &rest[at + spelling.len()..];
                    }
                }
                None => {
                    ids.extend(rest.bytes().map(u32::from));
                    break;
                }
            }
        }
        ids
    }

    fn push_dsml_wire_into_pipeline(
        pipeline: &mut OutputPipeline,
        text: &str,
        dsml_id: u32,
        extra: Option<(u32, &str)>,
    ) -> Vec<Event> {
        let marker = "｜DSML｜";
        let mut events = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let dsml_at = rest.find(marker);
            let extra_at = extra.and_then(|(_, spelling)| rest.find(spelling));
            let next = match (dsml_at, extra_at) {
                (Some(a), Some(b)) if b < a => Some((b, false)),
                (Some(a), _) => Some((a, true)),
                (None, Some(b)) => Some((b, false)),
                (None, None) => None,
            };
            match next {
                Some((at, is_dsml)) => {
                    if at > 0 {
                        events.extend(pipeline.push(Input::Text(&rest[..at])).unwrap());
                    }
                    if is_dsml {
                        events.extend(pipeline.push(Input::Token(dsml_id)).unwrap());
                        events.extend(pipeline.push(Input::Text(marker)).unwrap());
                        rest = &rest[at + marker.len()..];
                    } else {
                        let (id, spelling) = extra.unwrap();
                        events.extend(pipeline.push(Input::Token(id)).unwrap());
                        events.extend(pipeline.push(Input::Text(spelling)).unwrap());
                        rest = &rest[at + spelling.len()..];
                    }
                }
                None => {
                    events.extend(pipeline.push(Input::Text(rest)).unwrap());
                    break;
                }
            }
        }
        events
    }

    fn assert_dsml_close_eos(
        compiler: &GrammarCompiler,
        env: &OutputEnvelope,
        plan: &ToolGrammarPlan<'_>,
        sep: &str,
        wire: &str,
        dsml_id: u32,
        extra: Option<(u32, &str)>,
        context: &str,
    ) {
        let close_block = dsml_close_block(sep);
        assert!(wire.ends_with(&close_block), "{context}: wire must end with close block");
        let prefix = &wire[..wire.len() - close_block.len()];
        let prefix_ids = encode_dsml_text(prefix, dsml_id, extra);
        let close_ids = encode_dsml_text(&close_block, dsml_id, None);
        let mut rg = compiler
            .compile_with_strict_tools(None, Some(env), plan)
            .unwrap();
        for id in prefix_ids {
            rg.advance(id).unwrap_or_else(|error| panic!("{context}: {error}"));
        }
        assert!(
            !rg.allows(256),
            "{context}: EOS must be forbidden before the tool-calls close block"
        );
        for id in close_ids {
            rg.advance(id).unwrap_or_else(|error| panic!("{context}: {error}"));
        }
        assert!(
            rg.allows(256),
            "{context}: EOS must be allowed immediately after the tool-calls close block"
        );
        rg.advance(256).unwrap_or_else(|error| panic!("{context}: {error}"));
        assert!(rg.is_stopped(), "{context}: EOS must stop the grammar");
    }

    fn accepts_dsml_wire(
        compiler: &GrammarCompiler,
        env: &OutputEnvelope,
        plan: &ToolGrammarPlan<'_>,
        wire: &str,
        dsml_id: u32,
        extra: Option<(u32, &str)>,
    ) -> bool {
        let Ok(mut rg) = compiler.compile_with_strict_tools(None, Some(env), plan) else {
            return false;
        };
        for id in encode_dsml_text(wire, dsml_id, extra) {
            if rg.advance(id).is_err() {
                return false;
            }
        }
        rg.advance(256).is_ok()
    }

    fn assert_dsml_pipeline_tool(
        out_cfg: OutputConfig,
        wire: &str,
        dsml_id: u32,
        extra: Option<(u32, &str)>,
        tool: &str,
        input: &str,
        context: &str,
    ) {
        let mut pipeline = OutputPipeline::new(out_cfg);
        let mut events = push_dsml_wire_into_pipeline(&mut pipeline, wire, dsml_id, extra);
        events.extend(pipeline.finish(Termination::Eos).unwrap());
        let names: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                Event::ToolBegin { name, index, .. } => {
                    assert_eq!(*index, 0);
                    Some(name.as_str())
                }
                _ => None,
            })
            .collect();
        assert_eq!(names, vec![tool], "{context}: tool begin events");
        let arguments: String = events
            .iter()
            .filter_map(|event| match event {
                Event::ToolArguments { index, text } => {
                    assert_eq!(*index, 0);
                    Some(text.as_str())
                }
                _ => None,
            })
            .collect();
        let parsed: Value = serde_json::from_str(&arguments).unwrap();
        assert_eq!(parsed["input"].as_str().unwrap(), input, "{context}: tool input");
        assert!(
            events.iter().any(|event| matches!(event, Event::ToolEnd { index: 0 })),
            "{context}: tool end event"
        );
    }

    fn qwen_wire(wrapping: usize, tool: &str, body: &str) -> String {
        let nl = if wrapping > 0 { "\n" } else { "" };
        format!(
            "<tool_call><function={tool}><parameter=input>{nl}{body}{nl}</parameter></function></tool_call>"
        )
    }

    fn glm_wire(tool: &str, body: &str) -> String {
        format!(
            "<tool_call>{tool}<arg_key>input</arg_key><arg_value>{body}</arg_value></tool_call>"
        )
    }

    fn accepts_wire_bytes(
        compiler: &GrammarCompiler,
        env: &OutputEnvelope,
        plan: &ToolGrammarPlan<'_>,
        wire: &str,
    ) -> bool {
        let Ok(mut rg) = compiler.compile_with_strict_tools(None, Some(env), plan) else {
            return false;
        };
        for b in wire.bytes() {
            if rg.advance(u32::from(b)).is_err() {
                return false;
            }
        }
        rg.advance(256).is_ok()
    }

    fn assert_wire_eos_at_close(
        compiler: &GrammarCompiler,
        env: &OutputEnvelope,
        plan: &ToolGrammarPlan<'_>,
        wire: &str,
        close: &str,
        context: &str,
    ) {
        assert!(wire.ends_with(close), "{context}: wire must end with close delimiter");
        let prefix = &wire[..wire.len() - close.len()];
        let mut rg = compiler
            .compile_with_strict_tools(None, Some(env), plan)
            .unwrap();
        for b in prefix.bytes() {
            rg.advance(u32::from(b))
                .unwrap_or_else(|error| panic!("{context}: {error}"));
        }
        assert!(!rg.allows(256), "{context}: EOS before close delimiter");
        for b in close.bytes() {
            rg.advance(u32::from(b))
                .unwrap_or_else(|error| panic!("{context}: {error}"));
        }
        assert!(rg.allows(256), "{context}: EOS after close delimiter");
        rg.advance(256).unwrap_or_else(|error| panic!("{context}: {error}"));
        assert!(rg.is_stopped(), "{context}: EOS must stop the grammar");
    }

    #[test]
    fn custom_tool_lark_close_rewrite_consumes_dsml_wire_closing_delimiters() {
        const PRAGMA_BODY: &str = "// @exec:timeout=10\nconsole.log('</div>');\n";
        const PLAIN_BODY: &str = "echo HELLO\n<div>ok</div>";
        for special in [false, true] {
            let tok = if special {
                byte_tokenizer_with_special(&["｜DSML｜"])
            } else {
                byte_tokenizer_with(&["｜DSML｜"])
            };
            let dsml_id = tok.token_to_id("｜DSML｜").unwrap();
            let compiler =
                GrammarCompiler::new(&tok, 320, &[256, 257], &[(dsml_id, "｜DSML｜".into())])
                    .unwrap();
            for sep in ["", " "] {
                for single_call in [false, true] {
                    let (out_cfg, env, plan) = dsml_custom_setup(
                        dsml_id, sep, "exec", "lark", EXEC_LARK, single_call, true,
                    );
                    for body in ["echo HELLO", "echo </div> ok"] {
                        let wire = dsml_wire(sep, "exec", body);
                        let context = format!(
                            "DSML special={special} sep={sep:?} single={single_call} lark body={body:?}"
                        );
                        assert_dsml_close_eos(
                            &compiler, &env, &plan, sep, &wire, dsml_id, None, &context,
                        );
                        assert_dsml_pipeline_tool(
                            out_cfg.clone(),
                            &wire,
                            dsml_id,
                            None,
                            "exec",
                            body,
                            &context,
                        );
                        let smuggled = dsml_wire(sep, "exec", "echo a｜DSML｜b");
                        assert!(
                            !accepts_dsml_wire(&compiler, &env, &plan, &smuggled, dsml_id, None),
                            "{context}: DSML marker smuggling must be rejected"
                        );
                    }
                    let (out_cfg, env, plan) = dsml_custom_setup(
                        dsml_id,
                        sep,
                        "exec",
                        "regex",
                        r"[\s\S]+",
                        single_call,
                        true,
                    );
                    for body in ["echo HELLO", "echo </div> ok"] {
                        let wire = dsml_wire(sep, "exec", body);
                        let context = format!(
                            "DSML special={special} sep={sep:?} single={single_call} regex body={body:?}"
                        );
                        assert_dsml_close_eos(
                            &compiler, &env, &plan, sep, &wire, dsml_id, None, &context,
                        );
                        assert_dsml_pipeline_tool(
                            out_cfg.clone(),
                            &wire,
                            dsml_id,
                            None,
                            "exec",
                            body,
                            &context,
                        );
                    }
                    let smuggled = dsml_wire(sep, "exec", "echo a｜DSML｜b");
                    assert!(
                        !accepts_dsml_wire(&compiler, &env, &plan, &smuggled, dsml_id, None),
                        "DSML regex marker smuggling must be rejected"
                    );
                    let (out_cfg, env, plan) = dsml_custom_setup(
                        dsml_id,
                        sep,
                        "exec",
                        "lark",
                        CODEX_EXEC_LARK,
                        single_call,
                        true,
                    );
                    for body in [PRAGMA_BODY, PLAIN_BODY] {
                        let wire = dsml_wire(sep, "exec", body);
                        let context = format!(
                            "DSML special={special} sep={sep:?} single={single_call} codex body={body:?}"
                        );
                        assert_dsml_close_eos(
                            &compiler, &env, &plan, sep, &wire, dsml_id, None, &context,
                        );
                        assert_dsml_pipeline_tool(
                            out_cfg.clone(),
                            &wire,
                            dsml_id,
                            None,
                            "exec",
                            body,
                            &context,
                        );
                    }
                }
            }
        }

        // A merged BPE token spanning the custom body and the close delimiter.
        let tok = byte_tokenizer_with(&["｜DSML｜", "HELLO</"]);
        let dsml_id = tok.token_to_id("｜DSML｜").unwrap();
        let merged_id = tok.token_to_id("HELLO</").unwrap();
        let compiler =
            GrammarCompiler::new(&tok, 320, &[256, 257], &[(dsml_id, "｜DSML｜".into())]).unwrap();
        for sep in ["", " "] {
            let (out_cfg, env, plan) =
                dsml_custom_setup(dsml_id, sep, "exec", "lark", EXEC_LARK, false, true);
            let wire = dsml_wire(sep, "exec", "echo HELLO");
            let context = format!("DSML merged-token sep={sep:?}");
            assert_dsml_close_eos(
                &compiler,
                &env,
                &plan,
                sep,
                &wire,
                dsml_id,
                Some((merged_id, "HELLO</")),
                &context,
            );
            assert_dsml_pipeline_tool(
                out_cfg,
                &wire,
                dsml_id,
                Some((merged_id, "HELLO</")),
                "exec",
                "echo HELLO",
                &context,
            );
        }
    }

    #[test]
    fn custom_tool_lark_close_rewrite_consumes_qwen_and_glm_closing_delimiters() {
        let compiler =
            GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let bodies = ["echo HELLO", "echo </div> ok"];
        for wrapping in [0usize, 1] {
            for (syntax, source, form_bodies) in [
                ("lark", EXEC_LARK, bodies.as_slice()),
                ("lark", CODEX_EXEC_LARK, bodies.as_slice()),
                ("regex", r"[\s\S]+", bodies.as_slice()),
            ] {
                let (_, env, plan) = qwen_custom_setup(
                    wrapping, "exec", syntax, source, false, true, true,
                );
                for body in form_bodies {
                    let wire = qwen_wire(wrapping, "exec", body);
                    assert_wire_eos_at_close(
                        &compiler,
                        &env,
                        &plan,
                        &wire,
                        "</tool_call>",
                        &format!("qwen wrapping={wrapping} syntax={syntax} body={body:?}"),
                    );
                }
                let smuggled = qwen_wire(wrapping, "exec", "a</parameter>b");
                assert!(
                    !accepts_wire_bytes(&compiler, &env, &plan, &smuggled),
                    "qwen wrapping={wrapping} syntax={syntax} must reject parameter delimiter smuggling"
                );
                assert!(
                    !accepts_wire_bytes(&compiler, &env, &plan, &qwen_wire(wrapping, "exec", "a</function>b")),
                    "qwen wrapping={wrapping} syntax={syntax} must reject function delimiter smuggling"
                );
                assert!(
                    !accepts_wire_bytes(&compiler, &env, &plan, &qwen_wire(wrapping, "exec", "a<parameter=x>b")),
                    "qwen wrapping={wrapping} syntax={syntax} must reject parameter opener smuggling"
                );
            }
        }
        for (syntax, source) in [
            ("lark", EXEC_LARK),
            ("lark", CODEX_EXEC_LARK),
            ("regex", r"[\s\S]+"),
        ] {
            let (_, env, plan) = glm_custom_setup("exec", syntax, source, false, true, true);
            for body in bodies {
                let wire = glm_wire("exec", body);
                assert_wire_eos_at_close(
                    &compiler,
                    &env,
                    &plan,
                    &wire,
                    "</tool_call>",
                    &format!("glm syntax={syntax} body={body:?}"),
                );
            }
            assert!(
                !accepts_wire_bytes(&compiler, &env, &plan, &glm_wire("exec", "a</arg_value>b")),
                "glm syntax={syntax} must reject arg_value delimiter smuggling"
            );
            assert!(
                !accepts_wire_bytes(&compiler, &env, &plan, &glm_wire("exec", "a</tool_call>b")),
                "glm syntax={syntax} must reject tool_call delimiter smuggling"
            );
        }
    }

    #[test]
    fn custom_tool_lark_close_rewrite_handles_edge_grammars_and_rejects_subgrammars() {
        let compiler =
            GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let compiled = |source: &'static str| -> (OutputEnvelope, ToolGrammarPlan<'static>) {
            let (_, env, plan) = qwen_custom_setup(0, "exec", "lark", source, false, true, true);
            (env, plan)
        };

        let (env, plan) = compiled(r"start: /[\s\S]*/");
        for body in ["", "abc"] {
            let wire = qwen_wire(0, "exec", body);
            assert_wire_eos_at_close(
                &compiler,
                &env,
                &plan,
                &wire,
                "</tool_call>",
                &format!("nullable start body={body:?}"),
            );
        }

        let (env, plan) = compiled("start: line+\nline: /[^\\n]*\\n/\n");
        for (body, expected) in [("one\ntwo\n", true), ("no newline", false)] {
            let wire = qwen_wire(0, "exec", body);
            assert_eq!(
                accepts_wire_bytes(&compiler, &env, &plan, &wire),
                expected,
                "repeating line grammar body={body:?}"
            );
        }

        let (env, plan) = compiled(r#"start: "a" | "a" start"#);
        for (body, expected) in [("aaa", true), ("b", false)] {
            let wire = qwen_wire(0, "exec", body);
            assert_eq!(
                accepts_wire_bytes(&compiler, &env, &plan, &wire),
                expected,
                "right-recursive start body={body:?}"
            );
        }

        let (env, plan) = compiled("%ignore /[ \\t]+/\nstart: \"a\" \"b\"\n");
        for (body, expected) in [("ab", true), ("a b", true), ("a b  ", true), ("a b x", false)] {
            let wire = qwen_wire(0, "exec", body);
            assert_eq!(
                accepts_wire_bytes(&compiler, &env, &plan, &wire),
                expected,
                "ignore grammar body={body:?}"
            );
        }

        let (env, plan) = compiled(r#"start: "a"*"#);
        for (body, expected) in [("", true), ("a", true), ("aaa", true), ("b", false)] {
            let wire = qwen_wire(0, "exec", body);
            assert_eq!(
                accepts_wire_bytes(&compiler, &env, &plan, &wire),
                expected,
                "star quantifier body={body:?}"
            );
        }

        let (env, plan) = compiled("start: SOURCE OPT?\nSOURCE: /[\\s\\S]+/\nOPT: \"foo\"\n");
        for body in ["hello", "hellofoo", "line1\nline2"] {
            let wire = qwen_wire(0, "exec", body);
            assert_wire_eos_at_close(
                &compiler,
                &env,
                &plan,
                &wire,
                "</tool_call>",
                &format!("unbounded prefix before optional suffix body={body:?}"),
            );
        }

        let (env, plan) = compiled("start: @plain_answer\n");
        assert!(
            compiler
                .compile_with_strict_tools(None, Some(&env), &plan)
                .is_err(),
            "@subgrammar must be rejected through compile_with_strict_tools"
        );
        let Err(error) = compiler.compile_presented_strict_tools(None, Some(&env), &plan, None)
        else {
            panic!("@subgrammar must be rejected through compile_presented_strict_tools");
        };
        assert!(
            error.to_string().contains("subgrammar"),
            "unexpected @subgrammar rejection: {error}"
        );
    }

    #[test]
    fn custom_tool_lark_close_rewrite_handles_terminal_dags_and_optional_chains() {
        let compiler =
            GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let mut dag = String::from("start: T30\nT0: \"a\"\n");
        for index in 1..=30 {
            dag.push_str(&format!(
                "T{index}: T{} | T{}\n",
                index - 1,
                index - 1
            ));
        }
        let dag: &'static str = Box::leak(dag.into_boxed_str());
        let (_, env, plan) = qwen_custom_setup(0, "exec", "lark", dag, false, true, true);
        assert!(
            compiler.compile_with_strict_tools(None, Some(&env), &plan).is_ok(),
            "terminal DAG grammar must compile"
        );
        assert_wire_eos_at_close(
            &compiler,
            &env,
            &plan,
            &qwen_wire(0, "exec", "a"),
            "</tool_call>",
            "terminal DAG",
        );

        let (_, env, plan) = qwen_custom_setup(
            0,
            "exec",
            "lark",
            "start: \"a\"? \"b\"? \"c\"? \"d\"?",
            false,
            true,
            true,
        );
        for body in [
            "",
            "a",
            "b",
            "c",
            "d",
            "ab",
            "ac",
            "ad",
            "bc",
            "bd",
            "cd",
            "abc",
            "abd",
            "acd",
            "bcd",
            "abcd",
        ] {
            assert_wire_eos_at_close(
                &compiler,
                &env,
                &plan,
                &qwen_wire(0, "exec", body),
                "</tool_call>",
                &format!("optional chain body={body:?}"),
            );
        }

        let (_, env, plan) = qwen_custom_setup(
            0,
            "exec",
            "lark",
            "start: \"x\" \"y\" \"a\"? \"b\"?",
            false,
            true,
            true,
        );
        for body in ["xy", "xya", "xyb", "xyab"] {
            assert_wire_eos_at_close(
                &compiler,
                &env,
                &plan,
                &qwen_wire(0, "exec", body),
                "</tool_call>",
                &format!("mandatory prefix body={body:?}"),
            );
        }
        for body in ["x", "y", "ab", "xay"] {
            assert!(
                !accepts_wire_bytes(&compiler, &env, &plan, &qwen_wire(0, "exec", body)),
                "invalid body {body:?} must be rejected"
            );
        }
    }

    #[test]
    fn custom_tool_lark_close_rewrite_intersects_ignore_spans_with_delimiters() {
        let compiler =
            GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let source = "%ignore /[ \\t\\r\\n]+/\n%ignore /#[^\\n]*/\nstart: \"echo\" WORD\nWORD: /[a-z]+/\n";

        let tok = byte_tokenizer_with(&["｜DSML｜"]);
        let dsml_id = tok.token_to_id("｜DSML｜").unwrap();
        let dsml_compiler = GrammarCompiler::new(
            &tok,
            320,
            &[256, 257],
            &[(dsml_id, "｜DSML｜".into())],
        )
        .unwrap();
        let (dsml_cfg, dsml_env, dsml_plan) =
            dsml_custom_setup(dsml_id, "", "exec", "lark", source, false, true);
        let wire = dsml_wire("", "exec", "echo foo # comment");
        assert_dsml_close_eos(
            &dsml_compiler,
            &dsml_env,
            &dsml_plan,
            "",
            &wire,
            dsml_id,
            None,
            "DSML ignore comment",
        );
        assert_dsml_pipeline_tool(
            dsml_cfg,
            &wire,
            dsml_id,
            None,
            "exec",
            "echo foo # comment",
            "DSML ignore comment",
        );
        let mid_comment_wire = dsml_wire("", "exec", "echo # comment\nfoo");
        assert_dsml_close_eos(
            &dsml_compiler,
            &dsml_env,
            &dsml_plan,
            "",
            &mid_comment_wire,
            dsml_id,
            None,
            "DSML ignore mid-body comment",
        );
        for body in ["echo # ｜DSML｜\nfoo", "echo foo # ｜DSML｜"] {
            let wire = dsml_wire("", "exec", body);
            assert!(
                !accepts_dsml_wire(
                    &dsml_compiler,
                    &dsml_env,
                    &dsml_plan,
                    &wire,
                    dsml_id,
                    None
                ),
                "DSML ignore smuggling must be rejected for body {body:?}"
            );
        }

        let (_, qwen_env, qwen_plan) =
            qwen_custom_setup(0, "exec", "lark", source, false, true, true);
        assert_wire_eos_at_close(
            &compiler,
            &qwen_env,
            &qwen_plan,
            &qwen_wire(0, "exec", "echo foo # comment"),
            "</tool_call>",
            "Qwen ignore comment",
        );
        assert_wire_eos_at_close(
            &compiler,
            &qwen_env,
            &qwen_plan,
            &qwen_wire(0, "exec", "echo # comment\nfoo"),
            "</tool_call>",
            "Qwen ignore mid-body comment",
        );
        for body in [
            "echo # </parameter>\nfoo",
            "echo # </function>\nfoo",
            "echo foo # </function>",
        ] {
            assert!(
                !accepts_wire_bytes(
                    &compiler,
                    &qwen_env,
                    &qwen_plan,
                    &qwen_wire(0, "exec", body)
                ),
                "Qwen ignore smuggling must be rejected for body {body:?}"
            );
        }

        let (_, glm_env, glm_plan) =
            glm_custom_setup("exec", "lark", source, false, true, true);
        assert_wire_eos_at_close(
            &compiler,
            &glm_env,
            &glm_plan,
            &glm_wire("exec", "echo foo # comment"),
            "</tool_call>",
            "GLM ignore comment",
        );
        assert_wire_eos_at_close(
            &compiler,
            &glm_env,
            &glm_plan,
            &glm_wire("exec", "echo # comment\nfoo"),
            "</tool_call>",
            "GLM ignore mid-body comment",
        );
        for body in [
            "echo # </arg_value>\nfoo",
            "echo # </tool_call>\nfoo",
            "echo foo # </tool_call>",
        ] {
            assert!(
                !accepts_wire_bytes(
                    &compiler,
                    &glm_env,
                    &glm_plan,
                    &glm_wire("exec", body)
                ),
                "GLM ignore smuggling must be rejected for body {body:?}"
            );
        }

        let single_char = "%ignore /[^XY]/\nstart: \"X\" \"Y\"\n";
        let (_, qwen_env, qwen_plan) =
            qwen_custom_setup(0, "exec", "lark", single_char, false, true, true);
        for body in ["X<tag>Y", "X  Y"] {
            assert_wire_eos_at_close(
                &compiler,
                &qwen_env,
                &qwen_plan,
                &qwen_wire(0, "exec", body),
                "</tool_call>",
                &format!("Qwen single-char ignore accepted body={body:?}"),
            );
        }
        for body in ["X</parameter>Y", "X</function>Y", "XY</tool_call>"] {
            assert!(
                !accepts_wire_bytes(
                    &compiler,
                    &qwen_env,
                    &qwen_plan,
                    &qwen_wire(0, "exec", body)
                ),
                "Qwen single-char ignore smuggling must be rejected for body {body:?}"
            );
        }

        let (_, dsml_env, dsml_plan) =
            dsml_custom_setup(dsml_id, "", "exec", "lark", single_char, false, true);
        for body in ["X<tag>Y", "X  Y"] {
            let wire = dsml_wire("", "exec", body);
            assert_dsml_close_eos(
                &dsml_compiler,
                &dsml_env,
                &dsml_plan,
                "",
                &wire,
                dsml_id,
                None,
                &format!("DSML single-char ignore accepted body={body:?}"),
            );
        }
        for body in ["X｜DSML｜Y", "XY｜DSML｜"] {
            let wire = dsml_wire("", "exec", body);
            assert!(
                !accepts_dsml_wire(
                    &dsml_compiler,
                    &dsml_env,
                    &dsml_plan,
                    &wire,
                    dsml_id,
                    None
                ),
                "DSML single-char ignore smuggling must be rejected for body {body:?}"
            );
        }

        let (_, glm_env, glm_plan) =
            glm_custom_setup("exec", "lark", single_char, false, true, true);
        for body in ["X<tag>Y", "X  Y"] {
            assert_wire_eos_at_close(
                &compiler,
                &glm_env,
                &glm_plan,
                &glm_wire("exec", body),
                "</tool_call>",
                &format!("GLM single-char ignore accepted body={body:?}"),
            );
        }
        for body in ["X</arg_value>Y", "XY</tool_call>"] {
            assert!(
                !accepts_wire_bytes(
                    &compiler,
                    &glm_env,
                    &glm_plan,
                    &glm_wire("exec", body)
                ),
                "GLM single-char ignore smuggling must be rejected for body {body:?}"
            );
        }
    }

    #[test]
    fn custom_tool_lark_close_rewrite_blocks_two_half_ignore_smuggling() {
        let compiler =
            GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let tok_plain = byte_tokenizer_with(&["｜DSML｜"]);
        let dsml_plain_id = tok_plain.token_to_id("｜DSML｜").unwrap();
        let dsml_plain_compiler = GrammarCompiler::new(
            &tok_plain,
            320,
            &[256, 257],
            &[(dsml_plain_id, "｜DSML｜".into())],
        )
        .unwrap();
        let tok_special = byte_tokenizer_with_special(&["｜DSML｜"]);
        let dsml_special_id = tok_special.token_to_id("｜DSML｜").unwrap();
        let dsml_special_compiler = GrammarCompiler::new(
            &tok_special,
            320,
            &[256, 257],
            &[(dsml_special_id, "｜DSML｜".into())],
        )
        .unwrap();

        let check_qwen = |source: &'static str, accepts: &[&str], rejects: &[&str]| {
            for wrapping in [0usize, 1] {
                let (_, env, plan) =
                    qwen_custom_setup(wrapping, "exec", "lark", source, false, true, true);
                for body in accepts {
                    assert_wire_eos_at_close(
                        &compiler,
                        &env,
                        &plan,
                        &qwen_wire(wrapping, "exec", body),
                        "</tool_call>",
                        &format!(
                            "Qwen wrapping={wrapping} source={source:?} accept body={body:?}"
                        ),
                    );
                }
                for body in rejects {
                    assert!(
                        !accepts_wire_bytes(
                            &compiler,
                            &env,
                            &plan,
                            &qwen_wire(wrapping, "exec", body)
                        ),
                        "Qwen wrapping={wrapping} source={source:?} must reject body={body:?}"
                    );
                }
            }
        };

        let check_dsml = |source: &'static str, accepts: &[&str], rejects: &[&str]| {
            for (special, dsml_id, dsml_compiler) in [
                (false, dsml_plain_id, &dsml_plain_compiler),
                (true, dsml_special_id, &dsml_special_compiler),
            ] {
                let (_, env, plan) =
                    dsml_custom_setup(dsml_id, "", "exec", "lark", source, false, true);
                for body in accepts {
                    let wire = dsml_wire("", "exec", body);
                    assert_dsml_close_eos(
                        dsml_compiler,
                        &env,
                        &plan,
                        "",
                        &wire,
                        dsml_id,
                        None,
                        &format!("DSML special={special} source={source:?} accept body={body:?}"),
                    );
                }
                for body in rejects {
                    let wire = dsml_wire("", "exec", body);
                    assert!(
                        !accepts_dsml_wire(
                            dsml_compiler,
                            &env,
                            &plan,
                            &wire,
                            dsml_id,
                            None
                        ),
                        "DSML special={special} source={source:?} must reject body={body:?}"
                    );
                }
            }
        };

        let check_glm = |source: &'static str, accepts: &[&str], rejects: &[&str]| {
            let (_, env, plan) =
                glm_custom_setup("exec", "lark", source, false, true, true);
            for body in accepts {
                assert_wire_eos_at_close(
                    &compiler,
                    &env,
                    &plan,
                    &glm_wire("exec", body),
                    "</tool_call>",
                    &format!("GLM source={source:?} accept body={body:?}"),
                );
            }
            for body in rejects {
                assert!(
                    !accepts_wire_bytes(&compiler, &env, &plan, &glm_wire("exec", body)),
                    "GLM source={source:?} must reject body={body:?}"
                );
            }
        };

        let nullable_start = "%ignore /[^Z]/\nstart: \"Z\"?\n";
        let nullable_accepts = ["", "   ", "</tag>", "Z", "  Z  ", "Z  "];
        check_qwen(
            nullable_start,
            &nullable_accepts,
            &["</parameter>", "</function>", "</tool_call>"],
        );
        check_dsml(nullable_start, &nullable_accepts, &["｜DSML｜"]);
        check_glm(nullable_start, &nullable_accepts, &["</arg_value>", "</tool_call>"]);

        let trailing_optional = "%ignore /[^XY]/\nstart: \"X\" \"Y\"?\n";
        let trailing_accepts = ["X", "X  ", "  X  ", "X<tag>Y  ", "  X</tag>Y  "];
        check_qwen(
            trailing_optional,
            &trailing_accepts,
            &["X</parameter>", "X</function>", "X</tool_call>"],
        );
        check_dsml(trailing_optional, &trailing_accepts, &["X｜DSML｜"]);
        check_glm(
            trailing_optional,
            &trailing_accepts,
            &["X</arg_value>", "X</tool_call>"],
        );

        let nullable_frontier = "%ignore /[^XZ]/\nstart: \"X\" TAIL\nTAIL: /Z*/\n";
        let frontier_accepts = ["X", "X  ", "X  ZZ  "];
        check_qwen(
            nullable_frontier,
            &frontier_accepts,
            &["X</parameter>", "X</function>", "X</tool_call>"],
        );
        check_dsml(nullable_frontier, &frontier_accepts, &["X｜DSML｜"]);
        check_glm(
            nullable_frontier,
            &frontier_accepts,
            &["X</arg_value>", "X</tool_call>"],
        );

        let nullable_helper = "%ignore /[^XY]/\nstart: \"X\" opt\nopt: \"Y\"?\n";
        let helper_accepts = ["X", "X  Y  "];
        check_qwen(nullable_helper, &helper_accepts, &["X</parameter>"]);
        check_dsml(nullable_helper, &helper_accepts, &["X｜DSML｜"]);
        check_glm(nullable_helper, &helper_accepts, &["X</arg_value>"]);

        let recursive_nullable = "%ignore /[^XY]/\nstart: \"X\" start | \"Y\"?\n";
        let recursive_accepts = ["", "X", "X  X  Y  "];
        check_qwen(
            recursive_nullable,
            &recursive_accepts,
            &["</parameter>", "X</parameter>", "X  X</parameter>"],
        );
        check_dsml(
            recursive_nullable,
            &recursive_accepts,
            &["｜DSML｜", "X｜DSML｜", "X  X｜DSML｜"],
        );
        check_glm(
            recursive_nullable,
            &recursive_accepts,
            &["</arg_value>", "X</arg_value>", "X  X</arg_value>"],
        );

        let mid_nullable = "%ignore /[^XYZ]/\nstart: \"X\" MID \"Y\"\nMID: /Z*/\n";
        let mid_accepts = ["X  Y", "X  ZZ  Y"];
        check_qwen(mid_nullable, &mid_accepts, &["X</parameter>Y"]);
        check_dsml(mid_nullable, &mid_accepts, &["X｜DSML｜Y"]);
        check_glm(mid_nullable, &mid_accepts, &["X</arg_value>Y"]);

        let fused_trailing_opt = "%ignore /[ \\t]+/\nstart: BODY \"Y\"?\nBODY: /[^ \\tY]+/\n";
        let fused_accepts = [
            "hello",
            "hello   ",
            "   hello   ",
            "helloY",
            "hello   Y",
            "   hello<tag>   Y   ",
        ];
        check_qwen(
            fused_trailing_opt,
            &fused_accepts,
            &["hello</parameter>", "hello</function>   Y"],
        );
        check_dsml(
            fused_trailing_opt,
            &fused_accepts,
            &["hello｜DSML｜", "hello｜DSML｜   Y"],
        );
        check_glm(
            fused_trailing_opt,
            &fused_accepts,
            &["hello</arg_value>", "hello</tool_call>   Y"],
        );

        let nullable_fused = "%ignore /[ \\t]+/\nstart: \"X\" BODY\nBODY: /[^ \\t]*/\n";
        let nullable_fused_accepts = ["X", "X   ", "Xhello", "X   hello   "];
        check_qwen(
            nullable_fused,
            &nullable_fused_accepts,
            &["X</parameter>", "X   </function>"],
        );
        check_dsml(
            nullable_fused,
            &nullable_fused_accepts,
            &["X｜DSML｜", "X   ｜DSML｜"],
        );
        check_glm(
            nullable_fused,
            &nullable_fused_accepts,
            &["X</arg_value>", "X   </tool_call>"],
        );

        let empty_only_term = "%ignore /[^X]/\nstart: \"X\" EMPTY\nEMPTY: \"\"\n";
        let empty_only_accepts = ["X", "X  "];
        check_qwen(empty_only_term, &empty_only_accepts, &["X</parameter>"]);
        check_dsml(empty_only_term, &empty_only_accepts, &["X｜DSML｜"]);
        check_glm(empty_only_term, &empty_only_accepts, &["X</arg_value>"]);
    }

    #[test]
    fn custom_tool_lark_close_rewrite_handles_imports_aliases_and_multiline_syntax() {
        let compiler =
            GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        for (source, body) in [
            ("%import common.WS -> LF\nstart: \"a\" LF?\n", "a "),
            ("%import common.NEWLINE -> LF\nstart: \"a\" LF?\n", "a\n"),
        ] {
            let (_, env, plan) =
                qwen_custom_setup(1, "exec", "lark", source, false, true, true);
            assert!(
                compiler.compile_with_strict_tools(None, Some(&env), &plan).is_ok(),
                "{source} must compile"
            );
            assert_wire_eos_at_close(
                &compiler,
                &env,
                &plan,
                &qwen_wire(1, "exec", body),
                "</tool_call>",
                &format!("import alias fused close source={source:?} body={body:?}"),
            );
        }

        let source = "%import common.LF -> NL\nstart: \"a\" NL\n";
        let (_, env, plan) =
            qwen_custom_setup(0, "exec", "lark", source, false, true, true);
        assert!(
            compiler.compile_with_strict_tools(None, Some(&env), &plan).is_ok(),
            "%import common.LF alias must compile"
        );
        assert_wire_eos_at_close(
            &compiler,
            &env,
            &plan,
            &qwen_wire(0, "exec", "a\n"),
            "</tool_call>",
            "common.LF alias NL",
        );

        let source = "%import common (LF, CR)\nstart: \"a\" (LF | CR)?\n";
        let (_, env, plan) =
            qwen_custom_setup(0, "exec", "lark", source, false, true, true);
        assert!(
            compiler.compile_with_strict_tools(None, Some(&env), &plan).is_ok(),
            "multi-name import must compile"
        );
        for body in ["a", "a\n", "a\r"] {
            assert_wire_eos_at_close(
                &compiler,
                &env,
                &plan,
                &qwen_wire(0, "exec", body),
                "</tool_call>",
                &format!("multi-name import body={body:?}"),
            );
        }

        let source = "start: (\"a\" -> x\n| \"b\")\n";
        let (_, env, plan) =
            qwen_custom_setup(0, "exec", "lark", source, false, true, true);
        assert!(
            compiler.compile_with_strict_tools(None, Some(&env), &plan).is_ok(),
            "multiline alias must compile"
        );
        for body in ["a", "b"] {
            assert_wire_eos_at_close(
                &compiler,
                &env,
                &plan,
                &qwen_wire(0, "exec", body),
                "</tool_call>",
                &format!("multiline alias body={body:?}"),
            );
        }

        let source = "start: \"x\"\n    ITEM{1,2}\nITEM: /y/\n";
        let (_, env, plan) =
            qwen_custom_setup(0, "exec", "lark", source, false, true, true);
        if let Err(error) = compiler.compile_presented_strict_tools(None, Some(&env), &plan, None) {
            panic!("indented repetition continuation must compile: {error}");
        }
        for body in ["xy", "xyy"] {
            let mut rg = compiler
                .compile_presented_strict_tools(None, Some(&env), &plan, None)
                .unwrap();
            for b in qwen_wire(0, "exec", body).bytes() {
                rg.advance(u32::from(b))
                    .unwrap_or_else(|error| panic!("indented repetition body={body:?}: {error}"));
            }
            assert!(
                rg.allows(256),
                "indented repetition body={body:?} must allow EOS"
            );
        }
        let mut rg = compiler
            .compile_presented_strict_tools(None, Some(&env), &plan, None)
            .unwrap();
        let mut accepted = true;
        for b in qwen_wire(0, "exec", "x").bytes() {
            if rg.advance(u32::from(b)).is_err() {
                accepted = false;
                break;
            }
        }
        assert!(
            !(accepted && rg.allows(256)),
            "repetition continuation requires at least one ITEM"
        );

        let source =
            "start: \"a\"..\"z\" ~ 2 | X{1,3} | Y{2,} | Z? | W*\nX: /x/\nY: /y/\nZ: /z/\nW: /w/\n";
        let (_, env, plan) =
            qwen_custom_setup(0, "exec", "lark", source, false, true, true);
        if let Err(error) = compiler.compile_with_strict_tools(None, Some(&env), &plan) {
            panic!("quantifiers and char ranges must compile: {error}");
        }
        for body in ["ab", "xx", "yyy", "z", "www", ""] {
            assert_wire_eos_at_close(
                &compiler,
                &env,
                &plan,
                &qwen_wire(0, "exec", body),
                "</tool_call>",
                &format!("quantifiers body={body:?}"),
            );
        }
    }

    #[test]
    fn custom_tool_lark_close_rewrite_compiles_hyphenated_identifiers() {
        let compiler =
            GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let source = "start: my-rule\nmy-rule: MY-TOK\nMY-TOK: /a+/\n";
        let (_, env, plan) =
            qwen_custom_setup(0, "exec", "lark", source, false, true, true);
        assert!(
            compiler.compile_with_strict_tools(None, Some(&env), &plan).is_ok(),
            "hyphenated identifiers must compile"
        );
        assert_wire_eos_at_close(
            &compiler,
            &env,
            &plan,
            &qwen_wire(0, "exec", "aaa"),
            "</tool_call>",
            "hyphenated identifiers",
        );
        assert!(
            !accepts_wire_bytes(&compiler, &env, &plan, &qwen_wire(0, "exec", "bbb")),
            "hyphenated identifier grammar must reject non-matching input"
        );
    }

    #[test]
    fn namespaced_strict_and_custom_tools_exclude_bare_alias_under_auto() {
        let compiler =
            GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let strict_schema = json!({
            "type": "object",
            "properties": {
                "input": {"type": "string", "pattern": "^ok[0-9]+$"}
            },
            "required": ["input"],
            "additionalProperties": false
        });
        let custom_regex = "^ok[0-9]+$";

        // 1. QwenCoder: both StrictSchema and CustomGrammar under allow_undeclared = true.
        for constraint in [
            ToolConstraint::StrictSchema(&strict_schema),
            ToolConstraint::CustomGrammar {
                syntax: "regex",
                source: custom_regex,
            },
        ] {
            let (_, env, mut plan) =
                qwen_custom_setup(0, "db__lookup", "regex", custom_regex, true, false, false);
            plan.tools[0].bare_alias = Some("lookup".into());
            plan.tools[0].constraint = constraint;
            assert!(
                accepts_wire_bytes(&compiler, &env, &plan, &qwen_wire(0, "db__lookup", "ok42")),
                "canonical namespaced Qwen call with valid arg must be accepted"
            );
            assert!(
                !accepts_wire_bytes(&compiler, &env, &plan, &qwen_wire(0, "db__lookup", "bad")),
                "canonical namespaced Qwen call with invalid arg must be rejected"
            );
            assert!(
                !accepts_wire_bytes(&compiler, &env, &plan, &qwen_wire(0, "lookup", "ok42")),
                "bare alias of constrained namespaced Qwen tool must be rejected even with valid arg"
            );
            assert!(
                !accepts_wire_bytes(&compiler, &env, &plan, &qwen_wire(0, "lookup", "bad")),
                "bare alias of constrained namespaced Qwen tool must not slip through qwen_other_name"
            );
            assert!(
                accepts_wire_bytes(&compiler, &env, &plan, &qwen_wire(0, "other", "anything")),
                "unrelated undeclared Qwen tool must remain accepted under allow_undeclared"
            );
        }

        // 2. GlmArgumentTags: both StrictSchema and CustomGrammar under allow_undeclared = true.
        for constraint in [
            ToolConstraint::StrictSchema(&strict_schema),
            ToolConstraint::CustomGrammar {
                syntax: "regex",
                source: custom_regex,
            },
        ] {
            let (_, env, mut plan) =
                glm_custom_setup("db__lookup", "regex", custom_regex, true, false, false);
            plan.tools[0].bare_alias = Some("lookup".into());
            plan.tools[0].constraint = constraint;
            assert!(
                accepts_wire_bytes(&compiler, &env, &plan, &glm_wire("db__lookup", "ok42")),
                "canonical namespaced GLM call with valid arg must be accepted"
            );
            assert!(
                !accepts_wire_bytes(&compiler, &env, &plan, &glm_wire("db__lookup", "bad")),
                "canonical namespaced GLM call with invalid arg must be rejected"
            );
            assert!(
                !accepts_wire_bytes(&compiler, &env, &plan, &glm_wire("lookup", "ok42")),
                "bare alias of constrained namespaced GLM tool must be rejected even with valid arg"
            );
            assert!(
                !accepts_wire_bytes(&compiler, &env, &plan, &glm_wire("lookup", "bad")),
                "bare alias of constrained namespaced GLM tool must not slip through GLM_UNDECLARED_NAME"
            );
            assert!(
                accepts_wire_bytes(&compiler, &env, &plan, &glm_wire("other", "anything")),
                "unrelated undeclared GLM tool must remain accepted under allow_undeclared"
            );
        }

        // 3. DSML: both StrictSchema and CustomGrammar under allow_undeclared = true.
        let dsml_tokenizer = byte_tokenizer_with_special(&["｜DSML｜"]);
        let dsml_id = dsml_tokenizer.token_to_id("｜DSML｜").unwrap();
        let dsml_compiler =
            GrammarCompiler::new(&dsml_tokenizer, 320, &[256, 257], &[]).unwrap();
        for constraint in [
            ToolConstraint::StrictSchema(&strict_schema),
            ToolConstraint::CustomGrammar {
                syntax: "regex",
                source: custom_regex,
            },
        ] {
            let (_, env, mut plan) = dsml_custom_setup(
                dsml_id,
                "",
                "db__lookup",
                "regex",
                custom_regex,
                false,
                true,
            );
            plan.tools[0].bare_alias = Some("lookup".into());
            plan.tools[0].constraint = constraint;
            assert!(
                accepts_dsml_wire(
                    &dsml_compiler,
                    &env,
                    &plan,
                    &dsml_wire("", "db__lookup", "ok42"),
                    dsml_id,
                    None
                ),
                "canonical namespaced DSML call with valid arg must be accepted"
            );
            assert!(
                !accepts_dsml_wire(
                    &dsml_compiler,
                    &env,
                    &plan,
                    &dsml_wire("", "db__lookup", "bad"),
                    dsml_id,
                    None
                ),
                "canonical namespaced DSML call with invalid arg must be rejected"
            );
            assert!(
                !accepts_dsml_wire(
                    &dsml_compiler,
                    &env,
                    &plan,
                    &dsml_wire("", "lookup", "ok42"),
                    dsml_id,
                    None
                ),
                "bare alias of constrained namespaced DSML tool must be rejected even with valid arg"
            );
            assert!(
                !accepts_dsml_wire(
                    &dsml_compiler,
                    &env,
                    &plan,
                    &dsml_wire("", "lookup", "bad"),
                    dsml_id,
                    None
                ),
                "bare alias of constrained namespaced DSML tool must not slip through dsml_other_name"
            );
            assert!(
                accepts_dsml_wire(
                    &dsml_compiler,
                    &env,
                    &plan,
                    &dsml_wire("", "other", "anything"),
                    dsml_id,
                    None
                ),
                "unrelated undeclared DSML tool must remain accepted under allow_undeclared"
            );
        }
    }

    fn atem_compiler_and_controls(eot_is_eos: bool) -> (tokenizers::Tokenizer, GrammarCompiler, Vec<(u32, String)>, u32) {
        let tokenizer = byte_tokenizer_with_special(&[
            "<|start|>",
            "<|message|>",
            "<|eom|>",
            "<|eot|>",
        ]);
        let controls: Vec<(u32, String)> = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"]
            .into_iter()
            .map(|s| (tokenizer.token_to_id(s).unwrap(), s.to_owned()))
            .collect();
        let eos_ids: Vec<u32> = if eot_is_eos {
            vec![256, tokenizer.token_to_id("<|eot|>").unwrap()]
        } else {
            vec![256]
        };
        let eos = *eos_ids.last().unwrap();
        let compiler = GrammarCompiler::new(&tokenizer, 320, &eos_ids, &controls).unwrap();
        (tokenizer, compiler, controls, eos)
    }

    fn atem_envelope(start: OutputStart, tools: &[&str]) -> OutputEnvelope {
        OutputEnvelope {
            delimited_args: None,
            recipient: Some(crate::grammar::RecipientEnvelope {
                syntax: ToolParserKind::Atem,
                start,
                tools: tools.iter().map(|s| (*s).to_owned()).collect(),
            }),
            reasoning_end: None,
            tool: None,
            function: None,
            tool_ends_reasoning: false,
            response: None,
            message_close: None,
            tool_body_start: false,
        }
    }

    fn atem_encode(tokenizer: &tokenizers::Tokenizer, text: &str) -> Vec<u32> {
        tokenizer.encode(text, false).unwrap().get_ids().to_vec()
    }

    fn atem_accepts(
        tokenizer: &tokenizers::Tokenizer,
        grammar: &RequestGrammar,
        text: &str,
        eos: u32,
    ) -> bool {
        let mut g = grammar.clone();
        atem_encode(tokenizer, text)
            .into_iter()
            .chain([eos])
            .all(|id| g.advance(id).is_ok())
    }

    fn atem_round_trip(
        tokenizer: &tokenizers::Tokenizer,
        controls: &[(u32, String)],
        start: OutputStart,
        tools: &[&str],
        text: &str,
    ) -> Vec<Event> {
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.tools = Some(ToolParser {
            kind: ToolParserKind::Atem,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        syntax.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::RecipientHeaders,
            open: "<|start|>assistant to=self<|message|>".into(),
            close: "<|eom|>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec![],
        });
        let mut parser = OutputPipeline::new(OutputConfig {
            syntax,
            control_tokens: controls.to_vec(),
            content: TaggedConfig {
                structured: false,
                start,
                tools: tools
                    .iter()
                    .map(|name| {
                        json!({
                            "type": "function",
                            "function": {
                                "name": name,
                                "parameters": {"type": "object", "properties": {}}
                            }
                        })
                    })
                    .collect(),
            },
            structured_allows_tools: false,
        });
        let mut events = Vec::new();
        let mut pending = Vec::new();
        let flush_pending = |pending: &mut Vec<u32>,
                             parser: &mut OutputPipeline,
                             events: &mut Vec<Event>| {
            if !pending.is_empty() {
                let piece = tokenizer.decode(pending, false).unwrap();
                events.extend(parser.push(Input::Text(&piece)).unwrap());
                pending.clear();
            }
        };
        for id in atem_encode(tokenizer, text) {
            if let Some((_, marker)) = controls.iter().find(|(ctrl_id, _)| *ctrl_id == id) {
                flush_pending(&mut pending, &mut parser, &mut events);
                events.extend(parser.push(Input::Token(id)).unwrap());
                events.extend(parser.push(Input::Text(marker)).unwrap());
            } else {
                pending.push(id);
            }
        }
        flush_pending(&mut pending, &mut parser, &mut events);
        events.extend(parser.finish(Termination::Eos).unwrap());
        events
    }

    fn extracted_tool_calls(events: &[Event]) -> Vec<(String, Value)> {
        let mut calls = Vec::new();
        let mut current: Option<(String, String)> = None;
        for event in events {
            match event {
                Event::ToolBegin { name, .. } => {
                    current = Some((name.clone(), String::new()));
                }
                Event::ToolArguments { text, .. } => {
                    if let Some((_, buf)) = &mut current {
                        buf.push_str(text);
                    }
                }
                Event::ToolEnd { .. } => {
                    let (name, args) = current.take().unwrap();
                    calls.push((name, serde_json::from_str(&args).unwrap()));
                }
                _ => {}
            }
        }
        calls
    }

    #[test]
    fn forced_atem_constrains_recipients_starts_parameters_and_round_trips() {
        for has_lark_answer in [false, true] {
            for start in [
                OutputStart::RecipientHeader,
                OutputStart::RecipientFrame,
                OutputStart::Reasoning,
            ] {
                assert!(
                    compiles_forced_tool_choice(
                        ToolParserKind::Atem,
                        has_lark_answer,
                        Some(start)
                    ),
                    "expected ATEM forced choice enabled for {start:?} (lark={has_lark_answer})"
                );
            }
            for start in [Some(OutputStart::Content), Some(OutputStart::ToolBody), None] {
                assert!(
                    !compiles_forced_tool_choice(ToolParserKind::Atem, has_lark_answer, start),
                    "expected ATEM forced choice disabled for {start:?} (lark={has_lark_answer})"
                );
            }
        }

        let (tokenizer, compiler, controls, eos) = atem_compiler_and_controls(true);
        let resume = "<|eom|><|start|>assistant";
        let reasoning = format!(" to=self<|message|>Plan café 世界{resume}");
        let commentary = format!(" to=commentary<|message|>Checking.{resume}");
        let lookup_call = " to=lookup<|message|><atem:function_calls><atem:invoke name=\"lookup\"><atem:parameter name=\"q\">hello\n</atem:invoke> world</atem:parameter><atem:parameter name=\"n\">3</atem:parameter></atem:invoke></atem:function_calls>";
        let empty_call = " to=tool<|message|><atem:function_calls>\n<atem:invoke name=\"lookup\">\n</atem:invoke>\n</atem:function_calls>";
        let calc_call = " to=calc<|message|><atem:function_calls><atem:invoke name=\"calc\"><atem:parameter name=\"expr\">1+1</atem:parameter></atem:invoke></atem:function_calls>";

        let tools = ["lookup", "calc"];
        let make_plan = |single_call: bool| ToolGrammarPlan {
            tools: tools
                .iter()
                .map(|name| StrictToolSpec {
                    name: (*name).into(),
                    bare_alias: None,
                    constraint: ToolConstraint::Free,
                })
                .collect(),
            syntax: Some((ToolParserKind::Atem, 0, String::new())),
            dsml_token: None,
            allow_undeclared: false,
            require_call: true,
            single_call,
        };

        // Parallel allowed (`single_call: false`) across valid OutputStart modes.
        let parallel_plan = make_plan(false);
        let header_env = atem_envelope(OutputStart::RecipientHeader, &tools);
        let header_grammar = compiler
            .compile_presented_strict_tools(None, Some(&header_env), &parallel_plan, None)
            .unwrap();
        let parallel_stream = format!("{reasoning}{commentary}{lookup_call}{resume}{reasoning}{calc_call}");
        for stream in [lookup_call, empty_call, &parallel_stream] {
            assert!(
                atem_accepts(&tokenizer, &header_grammar, stream, eos),
                "header grammar should accept {stream}"
            );
            let events = atem_round_trip(
                &tokenizer,
                &controls,
                OutputStart::RecipientHeader,
                &tools,
                stream,
            );
            let calls = extracted_tool_calls(&events);
            assert!(!calls.is_empty(), "expected parsed tool call for {stream}");
        }
        let parallel_events = atem_round_trip(
            &tokenizer,
            &controls,
            OutputStart::RecipientHeader,
            &tools,
            &parallel_stream,
        );
        assert_eq!(
            extracted_tool_calls(&parallel_events),
            vec![
                (
                    "lookup".into(),
                    json!({"q": "hello\n</atem:invoke> world", "n": "3"})
                ),
                ("calc".into(), json!({"expr": "1+1"})),
            ]
        );
        let reasoning_text: String = parallel_events
            .iter()
            .filter_map(|e| match e {
                Event::Reasoning(r) => Some(r.as_str()),
                _ => None,
            })
            .collect();
        let content_text: String = parallel_events
            .iter()
            .filter_map(|e| match e {
                Event::Content(c) => Some(c.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning_text, "Plan café 世界Plan café 世界");
        assert_eq!(content_text, "Checking.");

        // Explicit rejections on header grammar.
        for bad in [
            "",
            " to=user<|message|>hello",
            &format!("{reasoning} to=user<|message|>done"),
            " to=other<|message|><atem:function_calls><atem:invoke name=\"other\"></atem:invoke></atem:function_calls>",
            " to=lookup<|message|><atem:function_calls><atem:invoke name=\"calc\"></atem:invoke></atem:function_calls>",
            " to=lookup.lookup<|message|><atem:function_calls><atem:invoke name=\"lookup\"></atem:invoke></atem:function_calls>",
            " to=lookup<|message|><atem:function_calls><atem:invoke name=\"lookup\"><atem:parameter name=\"\">x</atem:parameter></atem:invoke></atem:function_calls>",
            " to=lookup<|message|><atem:function_calls><atem:invoke name=\"lookup\"><atem:parameter name=\"q\">unclosed</atem:invoke></atem:function_calls>",
            " to=lookup<|message|><atem:function_calls><atem:invoke name=\"lookup\"><atem:parameter name=\"q\">cut<|eom|></atem:parameter></atem:invoke></atem:function_calls>",
            " to=lookup<|message|><atem:function_calls><atem:invoke name=\"lookup\"><atem:parameter name=\"q\">cut<|start|></atem:parameter></atem:invoke></atem:function_calls>",
            " to=lookup<|message|><atem:function_calls><atem:invoke name=\"lookup\"><atem:parameter name=\"q\">cut<|message|></atem:parameter></atem:invoke></atem:function_calls>",
            " to=self<|message|>foo<|start|>assistant to=user<|message|>bar<|eom|><|start|>assistant to=lookup<|message|><atem:function_calls><atem:invoke name=\"lookup\"></atem:invoke></atem:function_calls>",
            " to=self<|message|>foo<|message|>bar<|eom|><|start|>assistant to=lookup<|message|><atem:function_calls><atem:invoke name=\"lookup\"></atem:invoke></atem:function_calls>",
            " to=commentary<|message|>foo<|start|>bar<|eom|><|start|>assistant to=lookup<|message|><atem:function_calls><atem:invoke name=\"lookup\"></atem:invoke></atem:function_calls>",
            " to=commentary<|message|>foo<|message|>bar<|eom|><|start|>assistant to=lookup<|message|><atem:function_calls><atem:invoke name=\"lookup\"></atem:invoke></atem:function_calls>",
            &format!("{lookup_call}{resume}"),
            &format!("{lookup_call}{resume}{reasoning}"),
        ] {
            assert!(
                !atem_accepts(&tokenizer, &header_grammar, bad, eos),
                "header grammar should reject {bad:?}"
            );
        }

        // Ordinary byte-level text spelling `"<|start|>"` or `"<|message|>"` (not special
        // control token IDs) remains permitted inside frame and parameter bodies.
        let eom_suffix = format!(" ok{resume}{lookup_call}");
        for (prefix, literal, suffix) in [
            (" to=self<|message|>literal ", "<|start|>", eom_suffix.as_str()),
            (" to=self<|message|>literal ", "<|message|>", eom_suffix.as_str()),
            (
                " to=lookup<|message|><atem:function_calls><atem:invoke name=\"lookup\"><atem:parameter name=\"q\">literal ",
                "<|message|>",
                "</atem:parameter></atem:invoke></atem:function_calls>",
            ),
        ] {
            let mut g = header_grammar.clone();
            let accepted = atem_encode(&tokenizer, prefix)
                .into_iter()
                .chain(literal.as_bytes().iter().map(|&b| u32::from(b)))
                .chain(atem_encode(&tokenizer, suffix))
                .chain([eos])
                .all(|id| g.advance(id).is_ok());
            assert!(
                accepted,
                "ordinary byte text {literal:?} should remain accepted inside {prefix:?}"
            );
        }

        // Non-EOS `<|eot|>` cannot appear inside reasoning or parameter bodies.
        let (tok_no_eot_eos, comp_no_eot_eos, _, eos_only) = atem_compiler_and_controls(false);
        let no_eot_grammar = comp_no_eot_eos
            .compile_presented_strict_tools(None, Some(&header_env), &parallel_plan, None)
            .unwrap();
        for bad in [
            " to=self<|message|>early<|eot|>after<|eom|><|start|>assistant to=lookup<|message|><atem:function_calls><atem:invoke name=\"lookup\"></atem:invoke></atem:function_calls>",
            " to=lookup<|message|><atem:function_calls><atem:invoke name=\"lookup\"><atem:parameter name=\"q\">cut<|eot|></atem:parameter></atem:invoke></atem:function_calls>",
        ] {
            assert!(
                !atem_accepts(&tok_no_eot_eos, &no_eot_grammar, bad, eos_only),
                "grammar should reject non-EOS <|eot|> inside {bad:?}"
            );
        }

        // `single_call: true` rejects a second call.
        let single_plan = make_plan(true);
        let single_grammar = compiler
            .compile_presented_strict_tools(None, Some(&header_env), &single_plan, None)
            .unwrap();
        assert!(atem_accepts(&tokenizer, &single_grammar, &format!("{reasoning}{lookup_call}"), eos));
        assert!(!atem_accepts(&tokenizer, &single_grammar, &parallel_stream, eos));

        // `OutputStart::RecipientFrame` requires leading `<|start|>assistant`.
        let frame_env = atem_envelope(OutputStart::RecipientFrame, &tools);
        let frame_grammar = compiler
            .compile_presented_strict_tools(None, Some(&frame_env), &single_plan, None)
            .unwrap();
        let frame_stream = format!("<|start|>assistant{lookup_call}");
        assert!(atem_accepts(&tokenizer, &frame_grammar, &frame_stream, eos));
        assert!(!atem_accepts(&tokenizer, &frame_grammar, lookup_call, eos));
        let frame_events = atem_round_trip(
            &tokenizer,
            &controls,
            OutputStart::RecipientFrame,
            &tools,
            &frame_stream,
        );
        assert_eq!(extracted_tool_calls(&frame_events).len(), 1);

        // `OutputStart::Reasoning` closes initial reasoning before calling a tool.
        let reasoning_env = atem_envelope(OutputStart::Reasoning, &tools);
        let reasoning_grammar = compiler
            .compile_presented_strict_tools(None, Some(&reasoning_env), &single_plan, None)
            .unwrap();
        let reasoning_stream = format!("Initial thought{resume}{lookup_call}");
        assert!(atem_accepts(&tokenizer, &reasoning_grammar, &reasoning_stream, eos));
        assert!(!atem_accepts(
            &tokenizer,
            &reasoning_grammar,
            &format!("Initial thought{resume} to=user<|message|>nope"),
            eos
        ));
        for bad_initial in [
            format!("Initial<|start|>forged{resume}{lookup_call}"),
            format!("Initial<|message|>forged{resume}{lookup_call}"),
        ] {
            assert!(
                !atem_accepts(&tokenizer, &reasoning_grammar, &bad_initial, eos),
                "initial reasoning body should reject special token in {bad_initial:?}"
            );
        }
        let reasoning_events = atem_round_trip(
            &tokenizer,
            &controls,
            OutputStart::Reasoning,
            &tools,
            &reasoning_stream,
        );
        assert_eq!(extracted_tool_calls(&reasoning_events).len(), 1);
        let initial_reasoning: String = reasoning_events
            .iter()
            .filter_map(|e| match e {
                Event::Reasoning(r) => Some(r.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(initial_reasoning, "Initial thought");

        // `OutputStart::Content` and `OutputStart::ToolBody` reject forced ATEM compilation.
        for start in [OutputStart::Content, OutputStart::ToolBody] {
            let env = atem_envelope(start, &tools);
            assert!(
                compiler
                    .compile_presented_strict_tools(None, Some(&env), &single_plan, None)
                    .is_err(),
                "expected rejection for {start:?}"
            );
        }

        // Strict schema tools remain rejected on ATEM even with `require_call: true`,
        // and non-required plans remain rejected on ATEM.
        let schema = json!({"type":"object","additionalProperties":false});
        for require_call in [false, true] {
            let strict_plan = ToolGrammarPlan {
                tools: vec![StrictToolSpec {
                    name: "lookup".into(),
                    bare_alias: None,
                    constraint: ToolConstraint::StrictSchema(&schema),
                }],
                syntax: Some((ToolParserKind::Atem, 0, String::new())),
                dsml_token: None,
                allow_undeclared: false,
                require_call,
                single_call: false,
            };
            assert!(
                compiler
                    .compile_presented_strict_tools(None, Some(&header_env), &strict_plan, None)
                    .is_err(),
                "strict schema must stay rejected on ATEM (require_call={require_call})"
            );
        }
        let non_required = ToolGrammarPlan {
            require_call: false,
            ..make_plan(false)
        };
        assert!(
            compiler
                .compile_presented_strict_tools(None, Some(&header_env), &non_required, None)
                .is_err()
        );

        // CustomGrammar is treated as free wire syntax without marking `strict: true`,
        // without rejecting non-wire-ident names, and without charging uncompiled
        // custom-grammar bytes against the shared wire expansion budget.
        let mut presentation = TaggedConfig {
            structured: false,
            start: OutputStart::RecipientHeader,
            tools: vec![
                json!({"type":"function","function":{"name":"my tool"}}),
                json!({"type":"function","function":{"name":"big_a"}}),
                json!({"type":"function","function":{"name":"big_b"}}),
            ],
        };
        let large_regex = "a".repeat(150_000);
        let custom_plan = ToolGrammarPlan {
            tools: vec![
                StrictToolSpec {
                    name: "my tool".into(),
                    bare_alias: None,
                    constraint: ToolConstraint::CustomGrammar {
                        syntax: "lark",
                        source: "start: \"ok\"",
                    },
                },
                StrictToolSpec {
                    name: "big_a".into(),
                    bare_alias: None,
                    constraint: ToolConstraint::CustomGrammar {
                        syntax: "regex",
                        source: &large_regex,
                    },
                },
                StrictToolSpec {
                    name: "big_b".into(),
                    bare_alias: None,
                    constraint: ToolConstraint::CustomGrammar {
                        syntax: "regex",
                        source: &large_regex,
                    },
                },
            ],
            syntax: Some((ToolParserKind::Atem, 0, String::new())),
            dsml_token: None,
            allow_undeclared: false,
            require_call: true,
            single_call: true,
        };
        let custom_env = atem_envelope(OutputStart::RecipientHeader, &["my tool", "big_a", "big_b"]);
        let custom_grammar = compiler
            .compile_presented_strict_tools(
                None,
                Some(&custom_env),
                &custom_plan,
                Some(&mut presentation),
            )
            .unwrap();
        for tool in &presentation.tools {
            assert_ne!(tool["function"]["strict"], Value::Bool(true));
        }
        assert!(atem_accepts(
            &tokenizer,
            &custom_grammar,
            " to=tool<|message|><atem:function_calls><atem:invoke name=\"my tool\"><atem:parameter name=\"input\">free text</atem:parameter></atem:invoke></atem:function_calls>",
            eos
        ));
        assert!(atem_accepts(
            &tokenizer,
            &custom_grammar,
            " to=big_a<|message|><atem:function_calls><atem:invoke name=\"big_a\"><atem:parameter name=\"input\">free text</atem:parameter></atem:invoke></atem:function_calls>",
            eos
        ));
    }

    #[test]
    fn forced_atem_routes_reserved_and_special_tool_names_via_generic_tool_recipient() {
        let (tokenizer, compiler, controls, eos) = atem_compiler_and_controls(true);
        let tools = [
            "self",
            "user",
            "commentary",
            "tool",
            "my tool",
            "bell\x07tool",
            "a<|b",
            "q&a\"<x>'",
        ];
        let env = atem_envelope(OutputStart::RecipientHeader, &tools);
        let plan = ToolGrammarPlan {
            tools: tools
                .iter()
                .map(|name| StrictToolSpec {
                    name: (*name).into(),
                    bare_alias: None,
                    constraint: ToolConstraint::Free,
                })
                .collect(),
            syntax: Some((ToolParserKind::Atem, 0, String::new())),
            dsml_token: None,
            allow_undeclared: false,
            require_call: true,
            single_call: true,
        };
        let grammar = compiler
            .compile_presented_strict_tools(None, Some(&env), &plan, None)
            .unwrap();

        for name in tools {
            let escaped = super::super::escape_atem_attr(name);
            let generic_stream = format!(
                " to=tool<|message|><atem:function_calls><atem:invoke name=\"{escaped}\"><atem:parameter name=\"k\">v</atem:parameter></atem:invoke></atem:function_calls>"
            );
            assert!(
                atem_accepts(&tokenizer, &grammar, &generic_stream, eos),
                "expected to=tool invocation to accept {name:?}"
            );
            let events = atem_round_trip(
                &tokenizer,
                &controls,
                OutputStart::RecipientHeader,
                &tools,
                &generic_stream,
            );
            assert_eq!(
                extracted_tool_calls(&events),
                vec![(name.to_owned(), json!({"k": "v"}))],
                "round-trip mismatch for {name:?}"
            );
        }

        // Reserved, whitespace, control-char, and `<|` names must not emit as direct
        // `to=<name>` tool calls.
        for unsafe_name in ["self", "user", "commentary", "my tool", "bell\x07tool", "a<|b"] {
            let escaped = super::super::escape_atem_attr(unsafe_name);
            let direct_stream = format!(
                " to={unsafe_name}<|message|><atem:function_calls><atem:invoke name=\"{escaped}\"></atem:invoke></atem:function_calls>"
            );
            assert!(
                !atem_accepts(&tokenizer, &grammar, &direct_stream, eos),
                "unsafe name {unsafe_name:?} must not be accepted as direct to=<name> tool call"
            );
        }
    }

    #[test]
    fn forced_atem_32_tool_catalog_stays_within_parser_limits_and_round_trips() {
        let (tokenizer, compiler, controls, eos) = atem_compiler_and_controls(true);
        let owned_names: Vec<String> = (0..32).map(|i| format!("tool_{i:02}")).collect();
        let names: Vec<&str> = owned_names.iter().map(String::as_str).collect();
        let env = atem_envelope(OutputStart::RecipientHeader, &names);
        let plan = ToolGrammarPlan {
            tools: owned_names
                .iter()
                .map(|name| StrictToolSpec {
                    name: name.clone(),
                    bare_alias: None,
                    constraint: ToolConstraint::Free,
                })
                .collect(),
            syntax: Some((ToolParserKind::Atem, 0, String::new())),
            dsml_token: None,
            allow_undeclared: false,
            require_call: true,
            single_call: false,
        };
        let mut answer_props = Map::new();
        let mut answer_req = Vec::new();
        for i in 0..24 {
            let k = format!("field_{i:02}");
            answer_props.insert(k.clone(), json!({"type": "string"}));
            answer_req.push(json!(k));
        }
        let answer_schema = json!({
            "type": "object",
            "properties": answer_props,
            "required": answer_req,
            "additionalProperties": false
        });
        let grammar = compiler
            .compile_presented_strict_tools(
                Some(AnswerConstraint::Json(&answer_schema)),
                Some(&env),
                &plan,
                None,
            )
            .unwrap();
        let stream = " to=tool_00<|message|><atem:function_calls><atem:invoke name=\"tool_00\"><atem:parameter name=\"x\">a</atem:parameter></atem:invoke></atem:function_calls><|eom|><|start|>assistant to=tool<|message|><atem:function_calls><atem:invoke name=\"tool_31\"><atem:parameter name=\"y\">b</atem:parameter></atem:invoke></atem:function_calls>";
        assert!(atem_accepts(&tokenizer, &grammar, stream, eos));
        assert!(!atem_accepts(&tokenizer, &grammar, " to=user<|message|>{}", eos));
        assert!(!atem_accepts(
            &tokenizer,
            &grammar,
            " to=tool_99<|message|><atem:function_calls><atem:invoke name=\"tool_99\"></atem:invoke></atem:function_calls>",
            eos
        ));
        let events = atem_round_trip(
            &tokenizer,
            &controls,
            OutputStart::RecipientHeader,
            &names,
            stream,
        );
        assert_eq!(
            extracted_tool_calls(&events),
            vec![
                ("tool_00".into(), json!({"x": "a"})),
                ("tool_31".into(), json!({"y": "b"})),
            ]
        );
    }

    #[test]
    fn xml_function_elements_strict_custom_and_forced_grammars_round_trip() {
        assert!(compiles_custom_tool_grammar(
            ToolParserKind::XmlFunctionElements,
            "lark"
        ));
        assert!(compiles_custom_tool_grammar(
            ToolParserKind::XmlFunctionElements,
            "regex"
        ));
        assert!(compiles_forced_tool_choice(
            ToolParserKind::XmlFunctionElements,
            false,
            Some(OutputStart::Reasoning)
        ));
        assert!(!compiles_forced_tool_choice(
            ToolParserKind::XmlFunctionElements,
            true,
            Some(OutputStart::Content)
        ));

        let strict_schema = json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 3, "maxLength": 32},
                "mode": {"type": "string", "enum": ["plain", "a < b & c ]]> d"]},
                "code": {"type": "string", "minLength": 4},
                "lines": {"type": "integer", "minimum": 1, "maximum": 500},
                "tags": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["path", "mode", "code", "lines", "tags"],
            "additionalProperties": false
        });

        for use_special_tags in [false, true] {
            let tok = if use_special_tags {
                byte_tokenizer_with_special(&["<function", "</function>", "<param", "</param>"])
            } else {
                byte_tokenizer()
            };
            let compiler = GrammarCompiler::new(&tok, 320, &[256, 257], &[]).unwrap();
            let validator =
                validate_strict_tool_schema(&compiler, "db__write_snippet", &strict_schema)
                    .unwrap();

            let encode = |s: &str| -> Vec<u32> {
                if !use_special_tags {
                    return s.bytes().map(u32::from).collect();
                }
                let mut ids = Vec::new();
                let mut rest = s;
                let mut in_cdata = false;
                let mut json_depth = 0usize;
                let mut in_json_quote = false;
                let mut json_escaped = false;
                while !rest.is_empty() {
                    if !in_cdata && json_depth == 0 && let Some(after) = rest.strip_prefix("<![CDATA[") {
                        ids.extend("<![CDATA[".bytes().map(u32::from));
                        rest = after;
                        in_cdata = true;
                        continue;
                    }
                    if in_cdata {
                        if let Some(after) = rest.strip_prefix("]]>") {
                            ids.extend("]]>".bytes().map(u32::from));
                            rest = after;
                            in_cdata = false;
                        } else {
                            ids.push(u32::from(rest.as_bytes()[0]));
                            rest = &rest[1..];
                        }
                        continue;
                    }
                    if json_depth > 0 {
                        let b = rest.as_bytes()[0];
                        ids.push(u32::from(b));
                        rest = &rest[1..];
                        if in_json_quote {
                            if json_escaped {
                                json_escaped = false;
                            } else if b == b'\\' {
                                json_escaped = true;
                            } else if b == b'"' {
                                in_json_quote = false;
                            }
                        } else if b == b'"' {
                            in_json_quote = true;
                        } else if matches!(b, b'[' | b'{') {
                            json_depth += 1;
                        } else if matches!(b, b']' | b'}') {
                            json_depth -= 1;
                        }
                        continue;
                    }
                    let mut matched = false;
                    for marker in ["</function>", "</param>", "<function", "<param"] {
                        if let Some(after) = rest.strip_prefix(marker) {
                            ids.push(tok.token_to_id(marker).unwrap());
                            rest = after;
                            matched = true;
                            break;
                        }
                    }
                    if !matched {
                        let b = rest.as_bytes()[0];
                        if matches!(b, b'[' | b'{') {
                            json_depth = 1;
                        }
                        ids.push(u32::from(b));
                        rest = &rest[1..];
                    }
                }
                ids
            };

            let mut syntax = crate::model::testing::metadata().frontend;
            syntax.reasoning = Some(ReasoningParser {
                kind: ReasoningParserKind::ThinkTags,
                open: "<think>".into(),
                close: "</think>".into(),
                wrapping_newlines: 0,
                terminal_markers: vec!["<function".into()],
            });
            syntax.tools = Some(ToolParser {
                kind: ToolParserKind::XmlFunctionElements,
                wrapping_newlines: 0,
                tag_separator: String::new(),
                open: String::new(),
                close: String::new(),
                args_marker: String::new(),
                call_id_marker: String::new(),
            });
            let mut out_cfg = OutputConfig {
                syntax,
                control_tokens: vec![],
                content: TaggedConfig {
                    structured: false,
                    start: OutputStart::Reasoning,
                    tools: vec![
                        json!({"type":"function","function":{"name":"db__write_snippet","namespace":"db","parameters":strict_schema}}),
                        json!({"type":"function","function":{"name":"record_id","parameters":{"type":"object","properties":{"input":{"type":"string"}},"required":["input"]}}}),
                        json!({"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{"note":{"type":"string"}}}}}),
                    ],
                },
                structured_allows_tools: false,
            };
            let env = OutputPipeline::grammar_envelope(&out_cfg).unwrap();
            let auto_plan = ToolGrammarPlan {
                tools: vec![
                    StrictToolSpec {
                        name: "db__write_snippet".into(),
                        bare_alias: Some("write_snippet".into()),
                        constraint: ToolConstraint::StrictSchema(&strict_schema),
                    },
                    StrictToolSpec {
                        name: "record_id".into(),
                        bare_alias: None,
                        constraint: ToolConstraint::CustomGrammar {
                            syntax: "lark",
                            source: "start: \"ID-\" /[0-9]+/",
                        },
                    },
                    StrictToolSpec {
                        name: "ping".into(),
                        bare_alias: None,
                        constraint: ToolConstraint::Free,
                    },
                ],
                syntax: Some((ToolParserKind::XmlFunctionElements, 0, String::new())),
                dsml_token: None,
                allow_undeclared: true,
                require_call: false,
                single_call: false,
            };
            let grammar = compiler
                .compile_presented_strict_tools(
                    None,
                    Some(&env),
                    &auto_plan,
                    Some(&mut out_cfg.content),
                )
                .unwrap();

            let accepts = |g: &RequestGrammar, text: &str| -> bool {
                let mut rg = g.clone();
                encode(text)
                    .into_iter()
                    .chain([256])
                    .all(|id| rg.advance(id).is_ok())
            };

            let cdata_call = concat!(
                "Plan edit.</think>\n",
                "<function name=\"db__write_snippet\">",
                "<param name=\"path\">src/lib.rs</param>",
                "<param name=\"mode\">a &lt; b &amp; c ]]> d</param>",
                "<param name=\"code\"><![CDATA[if a < b && c {\n    println!(\"</param></function>\");\n}]]></param>",
                "<param name=\"lines\">42</param>",
                "<param name=\"tags\">[\"rust\",\"a]]>b</param></function><x>&y\"]</param>",
                "</function>"
            );
            assert!(
                accepts(&grammar, cdata_call),
                "special={use_special_tags} rejected valid CDATA strict XML call"
            );

            // Round-trip through char-streamed OutputPipeline and strict JSON-schema validator.
            let mut pipeline = OutputPipeline::new(out_cfg.clone());
            let mut events = Vec::new();
            for ch in cdata_call.chars() {
                events.extend(pipeline.push(Input::Text(&ch.to_string())).unwrap());
            }
            events.extend(pipeline.finish(Termination::Eos).unwrap());
            let calls = extracted_tool_calls(&events);
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].0, "db__write_snippet");
            assert_eq!(calls[0].1["mode"], "a < b & c ]]> d");
            assert_eq!(calls[0].1["tags"][1], "a]]>b</param></function><x>&y");
            validator.validate(&calls[0].1.to_string()).unwrap();

            // Direct `<function` terminating `<think>` reasoning + custom Lark tool + free tool.
            let direct_multi = concat!(
                "Thinking directly<function name=\"record_id\"><param name=\"input\">ID-77</param></function>\n",
                "<function name=\"ping\"><param name=\"note\"><![CDATA[a < b]]></param></function>"
            );
            assert!(
                accepts(&grammar, direct_multi),
                "special={use_special_tags} rejected direct reasoning-ending XML call"
            );

            // Non-call `<functional>` / `<functionnames>` prose remains valid under auto.
            if !use_special_tags {
                assert!(accepts(
                    &grammar,
                    "Done.</think>\nUse <functional>, <functionnames>, or <function id=\"1\"> in prose."
                ));
            }

            // Rejections: out-of-range integer, raw `<`/`&` outside CDATA on open strict string,
            // CDATA-wrapped strict non-string JSON container, invalid custom Lark value,
            // and bare alias bypass under allow_undeclared=true.
            for bad in [
                "Plan.</think><function name=\"db__write_snippet\"><param name=\"path\">src/lib.rs</param><param name=\"mode\">plain</param><param name=\"code\">abcd</param><param name=\"lines\">999</param><param name=\"tags\">[]</param></function>",
                "Plan.</think><function name=\"db__write_snippet\"><param name=\"path\">a&lt;b</param><param name=\"mode\">plain</param><param name=\"code\">abcd</param><param name=\"lines\">5</param><param name=\"tags\">[]</param></function>",
                "Plan.</think><function name=\"db__write_snippet\"><param name=\"path\">src/lib.rs</param><param name=\"mode\">plain</param><param name=\"code\">abcd</param><param name=\"lines\">5</param><param name=\"tags\"><![CDATA[[\"a]]>b\"]]]></param></function>",
                "Plan.</think><function name=\"record_id\"><param name=\"input\">BAD</param></function>",
                "Plan.</think><function name=\"write_snippet\"><param name=\"path\">src/lib.rs</param><param name=\"mode\">plain</param><param name=\"code\">abcd</param><param name=\"lines\">5</param><param name=\"tags\">[]</param></function>",
            ] {
                assert!(
                    !accepts(&grammar, bad),
                    "special={use_special_tags} failed to reject {bad}"
                );
            }

            // Forced tool_choice (`require_call: true`, `single_call: true`, `allow_undeclared: false`).
            let forced_plan = ToolGrammarPlan {
                allow_undeclared: false,
                require_call: true,
                single_call: true,
                ..auto_plan
            };
            let forced = compiler
                .compile_presented_strict_tools(None, Some(&env), &forced_plan, None)
                .unwrap();
            assert!(accepts(
                &forced,
                "Think.</think><function name=\"ping\"></function>"
            ));
            assert!(!accepts(&forced, "Think.</think>Just prose."));
            assert!(!accepts(
                &forced,
                "Think.</think><function name=\"undeclared\"></function>"
            ));
            assert!(!accepts(
                &forced,
                "Think.</think><function name=\"ping\"></function><function name=\"ping\"></function>"
            ));

            // Ordinary-byte `<function name=...>` inside `<think>` reasoning when `<function` is a
            // `special: true` token must be rejected in both `xml_rdone` (before `</think>`) and
            // `xml_rtool` (before special `<function`), while benign ordinary-byte `<functional>`
            // or `<function id="1">` inside reasoning remains accepted and emits zero tool calls.
            if use_special_tags {
                let accepts_raw_ids = |g: &RequestGrammar, ids: Vec<u32>| -> bool {
                    let mut rg = g.clone();
                    ids.into_iter().chain([256]).all(|id| rg.advance(id).is_ok())
                };
                for smuggled in [
                    "Plan. <function name=\"db__write_snippet\"><param name=\"lines\">999</param></function></think>Answer.",
                    "Plan. <function name='ping'></function></think>Answer.",
                    "Plan. <function\nname = \"undeclared\"></function></think>Answer.",
                ] {
                    let raw_ids: Vec<u32> = smuggled.bytes().map(u32::from).collect();
                    assert!(
                        !accepts_raw_ids(&grammar, raw_ids),
                        "ordinary-byte tool call in xml_rdone escaped strict grammar: {smuggled}"
                    );
                }
                let mut rtool_smuggled: Vec<u32> =
                    b"Plan. <function name=\"undeclared\"></function> "
                        .iter()
                        .copied()
                        .map(u32::from)
                        .collect();
                rtool_smuggled.extend(encode("<function name=\"ping\"></function>"));
                assert!(
                    !accepts_raw_ids(&forced, rtool_smuggled),
                    "ordinary-byte tool call in xml_rtool escaped forced single-call grammar"
                );

                let benign_reasoning =
                    "Plan <functional> and <function id=\"1\"> tags.</think>Answer.";
                let benign_ids: Vec<u32> = benign_reasoning.bytes().map(u32::from).collect();
                assert!(accepts_raw_ids(&grammar, benign_ids));
                let mut benign_pipe = OutputPipeline::new(out_cfg.clone());
                let mut benign_events = Vec::new();
                for b in benign_reasoning.bytes() {
                    let s = std::str::from_utf8(std::slice::from_ref(&b)).unwrap();
                    benign_events.extend(benign_pipe.push(Input::Text(s)).unwrap());
                }
                benign_events.extend(benign_pipe.finish(Termination::Eos).unwrap());
                assert!(extracted_tool_calls(&benign_events).is_empty());
            }

            // `ToolConstraint::Free` tool names containing `"`, `<`, `>`, `\r`, or `\n` fail
            // closed with `AdmissionError::Grammar` (HTTP 400) rather than compiling unparseable
            // `<function name="...">` attribute framing.
            for bad_free_name in [
                "bad\"quote",
                "bad<lt",
                "bad>gt",
                "bad\nnewline",
                "bad\rcr",
                "",
            ] {
                let bad_plan = ToolGrammarPlan {
                    tools: vec![StrictToolSpec {
                        name: bad_free_name.into(),
                        bare_alias: None,
                        constraint: ToolConstraint::Free,
                    }],
                    syntax: Some((ToolParserKind::XmlFunctionElements, 0, String::new())),
                    dsml_token: None,
                    allow_undeclared: false,
                    require_call: true,
                    single_call: true,
                };
                let Err(err) =
                    compiler.compile_presented_strict_tools(None, Some(&env), &bad_plan, None)
                else {
                    panic!("expected grammar admission error for {bad_free_name:?}");
                };
                assert!(
                    matches!(err, crate::Error::Admission(crate::AdmissionError::Grammar(_))),
                    "unexpected error for bad free tool name {bad_free_name:?}: {err:?}"
                );
            }
        }
    }

    #[test]
    fn no_tools_wire_grammar_blocks_calls_for_all_supported_syntaxes() {
        use crate::output::tagged::OutputStart;

        // 1. DelimitedArgsJson (Content and Reasoning starts).
        {
            let mut tokenizer = crate::grammar::tests::byte_tokenizer();
            tokenizer
                .add_special_tokens(
                    ["[TOOL_CALLS]", "[ARGS]", "[CALL_ID]"]
                        .map(|t| tokenizers::AddedToken::from(t, true)),
                )
                .unwrap();
            tokenizer
                .add_tokens(
                    ["[THINK]", "[/THINK]"].map(|t| tokenizers::AddedToken::from(t, false)),
                )
                .unwrap();
            let tok = |s: &str| tokenizer.token_to_id(s).unwrap();
            let think_open = tok("[THINK]");
            let think_close = tok("[/THINK]");
            let tool_calls = tok("[TOOL_CALLS]");
            let args = tok("[ARGS]");
            let delimiters = vec![
                (think_open, "[THINK]".to_owned()),
                (think_close, "[/THINK]".to_owned()),
            ];
            let vocab = tokenizer.get_vocab_size(true);
            let compiler = GrammarCompiler::new(&tokenizer, vocab, &[256], &delimiters).unwrap();
            let make_env = |start: OutputStart| OutputEnvelope {
                recipient: None,
                delimited_args: Some(crate::grammar::DelimitedArgsEnvelope {
                    start,
                    call_open: "[TOOL_CALLS]".into(),
                    args_marker: "[ARGS]".into(),
                    call_id_marker: Some("[CALL_ID]".into()),
                    reasoning_open: Some("[THINK]".into()),
                    reasoning_close: Some("[/THINK]".into()),
                    tools: Vec::new(),
                }),
                reasoning_end: Some("[/THINK]".into()),
                tool: None,
                function: None,
                tool_ends_reasoning: false,
                tool_body_start: false,
                response: None,
                message_close: None,
            };
            let syntax = Some((ToolParserKind::DelimitedArgsJson, 0, String::new()));
            let bytes = |s: &str| s.bytes().map(u32::from).collect::<Vec<_>>();
            let accepts = |g: &RequestGrammar, tokens: &[u32]| {
                let mut g = g.clone();
                tokens.iter().all(|&id| g.advance(id).is_ok()) && g.advance(256).is_ok()
            };

            let content_env = make_env(OutputStart::Content);
            assert!(compiles_no_tool_choice(
                ToolParserKind::DelimitedArgsJson,
                Some(&content_env),
                None,
            ));
            let content_g = compiler
                .compile_no_tools(Some(&content_env), syntax.clone(), None)
                .unwrap();
            assert!(accepts(&content_g, &bytes("Final synthesis.")));
            assert!(accepts(&content_g, &[]));
            let mut thought_answer = vec![think_open];
            thought_answer.extend(bytes("plan"));
            thought_answer.push(think_close);
            thought_answer.extend(bytes("Final synthesis."));
            assert!(accepts(&content_g, &thought_answer));

            let mut call = vec![tool_calls];
            call.extend(bytes("read"));
            call.push(args);
            call.extend(bytes("{}"));
            assert!(!accepts(&content_g, &call));
            let mut prose_then_call = bytes("Let me check ");
            prose_then_call.extend_from_slice(&call);
            assert!(!accepts(&content_g, &prose_then_call));
            let mut thought_with_call = vec![think_open];
            thought_with_call.extend(bytes("plan"));
            thought_with_call.extend_from_slice(&call);
            assert!(!accepts(&content_g, &thought_with_call));
            let mut thought_then_call = vec![think_open];
            thought_then_call.extend(bytes("plan"));
            thought_then_call.push(think_close);
            thought_then_call.extend_from_slice(&call);
            assert!(!accepts(&content_g, &thought_then_call));

            let reasoning_env = make_env(OutputStart::Reasoning);
            assert!(compiles_no_tool_choice(
                ToolParserKind::DelimitedArgsJson,
                Some(&reasoning_env),
                None,
            ));
            let reasoning_g = compiler
                .compile_no_tools(Some(&reasoning_env), syntax, None)
                .unwrap();
            let mut r_ok = bytes("plan");
            r_ok.push(think_close);
            r_ok.extend(bytes("Answer."));
            assert!(accepts(&reasoning_g, &r_ok));
            let mut r_bad = bytes("plan");
            r_bad.push(think_close);
            r_bad.extend_from_slice(&call);
            assert!(!accepts(&reasoning_g, &r_bad));
        }

        // 2. DSML (DeepSeek).
        {
            let dsml_str = "｜DSML｜";
            let tokenizer = byte_tokenizer_with_special(&[dsml_str]);
            let dsml_id = tokenizer.token_to_id(dsml_str).unwrap();
            let vocab = tokenizer.get_vocab_size(true);
            let compiler = GrammarCompiler::new(&tokenizer, vocab, &[256], &[]).unwrap();
            let dsml_tok = (dsml_id, dsml_str.to_owned());
            let env = OutputEnvelope {
                recipient: None,
                delimited_args: None,
                reasoning_end: Some("</think>".into()),
                tool: None,
                function: None,
                tool_ends_reasoning: false,
                tool_body_start: false,
                response: None,
                message_close: None,
            };
            assert!(compiles_no_tool_choice(
                ToolParserKind::Dsml,
                Some(&env),
                Some(&dsml_tok),
            ));
            assert!(!compiles_no_tool_choice(
                ToolParserKind::Dsml,
                Some(&env),
                None,
            ));
            let g = compiler
                .compile_no_tools(
                    Some(&env),
                    Some((ToolParserKind::Dsml, 0, " ".into())),
                    Some(dsml_tok),
                )
                .unwrap();
            let bytes = |s: &str| s.bytes().map(u32::from).collect::<Vec<_>>();
            let accepts = |tokens: &[u32]| {
                let mut g = g.clone();
                tokens.iter().all(|&id| g.advance(id).is_ok()) && g.advance(256).is_ok()
            };
            assert!(accepts(&bytes("reasoning</think>Final answer with <b>tags</b>.")));
            let mut call_tok = bytes("reasoning</think><");
            call_tok.push(dsml_id);
            call_tok.extend(bytes(" calls></"));
            call_tok.push(dsml_id);
            call_tok.extend(bytes(" calls>"));
            assert!(!accepts(&call_tok));
            assert!(!accepts(&bytes("reasoning</think><｜DSML｜ calls>")));
        }

        let tagged_no_tool_envelope = |kind: ToolParserKind, terminal_markers: Vec<String>| {
            let mut syntax = crate::model::testing::metadata().frontend;
            syntax.tools = Some(ToolParser {
                kind,
                wrapping_newlines: 0,
                tag_separator: String::new(),
                open: String::new(),
                close: String::new(),
                args_marker: String::new(),
                call_id_marker: String::new(),
            });
            syntax.reasoning = Some(ReasoningParser {
                kind: ReasoningParserKind::ThinkTags,
                open: "<think>".into(),
                close: "</think>".into(),
                wrapping_newlines: 0,
                terminal_markers,
            });
            OutputPipeline::grammar_envelope(&OutputConfig {
                syntax,
                control_tokens: Vec::new(),
                content: TaggedConfig {
                    structured: false,
                    start: OutputStart::Reasoning,
                    tools: Vec::new(),
                },
                structured_allows_tools: false,
            })
            .unwrap()
        };

        // 3. QwenCoder via OutputPipeline::grammar_envelope (including tool_ends_reasoning with
        // empty content.tools, literal mentions, and special-token delimiters).
        {
            let compiler =
                GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
            let env =
                tagged_no_tool_envelope(ToolParserKind::QwenCoder, vec!["<tool_call>".into()]);
            assert!(env.tool.is_none());
            assert!(env.tool_ends_reasoning);
            assert!(compiles_no_tool_choice(
                ToolParserKind::QwenCoder,
                Some(&env),
                None,
            ));
            let g = compiler
                .compile_no_tools(
                    Some(&env),
                    Some((ToolParserKind::QwenCoder, 0, String::new())),
                    None,
                )
                .unwrap();
            let accepts = |s: &str| {
                let mut g = g.clone();
                s.bytes().all(|b| g.advance(u32::from(b)).is_ok()) && g.advance(256).is_ok()
            };
            assert!(accepts("plan</think>Final answer."));
            assert!(accepts("plan</think>Use <tool_call> tags for tools."));
            assert!(!accepts(
                "plan</think><tool_call><function=read><parameter=p>a</parameter></function></tool_call>"
            ));
            assert!(!accepts("plan</think><function=read></function>"));
            assert!(!accepts(
                "plan<tool_call><function=read></function></tool_call>"
            ));
            assert!(!accepts(
                "plan<tool_call><function=read></function></tool_call></think>Final answer."
            ));

            // Special-token `<tool_call>` inside open reasoning is also blocked when
            // `terminal_markers` declares `<tool_call>`.
            let sp_tokenizer = byte_tokenizer_with_special(&QWEN_SPECIAL_MARKERS);
            let sp_compiler =
                GrammarCompiler::new(&sp_tokenizer, 320, &[256, 257], &[]).unwrap();
            let sp_g = sp_compiler
                .compile_no_tools(
                    Some(&env),
                    Some((ToolParserKind::QwenCoder, 0, String::new())),
                    None,
                )
                .unwrap();
            let sp_accepts = |text: &str| {
                let mut g = sp_g.clone();
                qwen_special_ids(&sp_tokenizer, text)
                    .into_iter()
                    .chain([256])
                    .all(|id| g.advance(id).is_ok())
            };
            assert!(sp_accepts("plan\x03Final answer."));
            assert!(!sp_accepts(
                "plan\x01<function=read></function>\x02\x03Final answer."
            ));

            // Without `terminal_markers`, `tool_ends_reasoning` stays false.
            let plain_env = tagged_no_tool_envelope(ToolParserKind::QwenCoder, Vec::new());
            assert!(!plain_env.tool_ends_reasoning);
        }

        // 4. GlmArgumentTags via OutputPipeline::grammar_envelope (including tool_ends_reasoning
        // with empty content.tools and literal mentions).
        {
            let compiler =
                GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
            let env = tagged_no_tool_envelope(
                ToolParserKind::GlmArgumentTags,
                vec!["<tool_call>".into()],
            );
            assert!(env.tool.is_none());
            assert!(env.tool_ends_reasoning);
            assert!(compiles_no_tool_choice(
                ToolParserKind::GlmArgumentTags,
                Some(&env),
                None,
            ));
            let g = compiler
                .compile_no_tools(
                    Some(&env),
                    Some((ToolParserKind::GlmArgumentTags, 0, String::new())),
                    None,
                )
                .unwrap();
            let accepts = |s: &str| {
                let mut g = g.clone();
                s.bytes().all(|b| g.advance(u32::from(b)).is_ok()) && g.advance(256).is_ok()
            };
            assert!(accepts("plan</think>Final answer."));
            assert!(accepts("plan</think>Mentioning <tool_call> in prose works."));
            assert!(!accepts(
                "plan</think><tool_call>read<arg_key>p</arg_key><arg_value>a</arg_value></tool_call>"
            ));
            assert!(!accepts("plan</think><tool_call>read</tool_call>"));
            assert!(!accepts("plan<tool_call>read</tool_call>"));
            assert!(!accepts("plan<tool_call>read</tool_call></think>Final answer."));

            let plain_env = tagged_no_tool_envelope(ToolParserKind::GlmArgumentTags, Vec::new());
            assert!(!plain_env.tool_ends_reasoning);
        }

        // 5. HyArgumentTags via OutputPipeline::grammar_envelope (including tool_ends_reasoning
        // with empty content.tools, ordinary-byte and special-token delimiters, and Content start).
        {
            let special_tags = [
                "<think:opensource>",
                "</think:opensource>",
                "<tool_calls:opensource>",
                "</tool_calls:opensource>",
                "<tool_call:opensource>",
                "</tool_call:opensource>",
                "<arg_key:opensource>",
                "</arg_key:opensource>",
                "<arg_value:opensource>",
                "</arg_value:opensource>",
            ];
            let hy_no_tool_envelope =
                |start: OutputStart, terminal_markers: Vec<String>| -> OutputEnvelope {
                    let mut syntax = crate::model::testing::metadata().frontend;
                    syntax.tools = Some(ToolParser {
                        kind: ToolParserKind::HyArgumentTags,
                        wrapping_newlines: 0,
                        tag_separator: String::new(),
                        open: String::new(),
                        close: String::new(),
                        args_marker: String::new(),
                        call_id_marker: String::new(),
                    });
                    syntax.reasoning = Some(ReasoningParser {
                        kind: ReasoningParserKind::ThinkTags,
                        open: "<think:opensource>".into(),
                        close: "</think:opensource>".into(),
                        wrapping_newlines: 0,
                        terminal_markers,
                    });
                    OutputPipeline::grammar_envelope(&OutputConfig {
                        syntax,
                        control_tokens: Vec::new(),
                        content: TaggedConfig {
                            structured: false,
                            start,
                            tools: Vec::new(),
                        },
                        structured_allows_tools: false,
                    })
                    .unwrap()
                };

            let env = hy_no_tool_envelope(
                OutputStart::Reasoning,
                vec!["<tool_calls:opensource>".into()],
            );
            assert!(env.tool.is_none());
            assert!(env.tool_ends_reasoning);
            assert!(compiles_no_tool_choice(
                ToolParserKind::HyArgumentTags,
                Some(&env),
                None,
            ));

            let plain_env = hy_no_tool_envelope(OutputStart::Reasoning, Vec::new());
            assert!(!plain_env.tool_ends_reasoning);

            let content_env = hy_no_tool_envelope(OutputStart::Content, Vec::new());
            assert!(compiles_no_tool_choice(
                ToolParserKind::HyArgumentTags,
                Some(&content_env),
                None,
            ));

            for use_special_tags in [false, true] {
                let tok = if use_special_tags {
                    byte_tokenizer_with_special(&special_tags)
                } else {
                    byte_tokenizer()
                };
                let compiler = GrammarCompiler::new(&tok, 320, &[256, 257], &[]).unwrap();
                let encode = |wire: &str| -> Vec<u32> {
                    if !use_special_tags {
                        return wire.bytes().map(u32::from).collect();
                    }
                    let mut ids = Vec::new();
                    let mut rest = wire;
                    while !rest.is_empty() {
                        let mut matched = false;
                        for marker in special_tags {
                            if let Some(after) = rest.strip_prefix(marker) {
                                ids.push(tok.token_to_id(marker).unwrap());
                                rest = after;
                                matched = true;
                                break;
                            }
                        }
                        if !matched {
                            ids.push(u32::from(rest.as_bytes()[0]));
                            rest = &rest[1..];
                        }
                    }
                    ids
                };
                let accepts_ids = |g: &RequestGrammar, ids: &[u32]| {
                    let mut g = g.clone();
                    ids.iter().all(|&id| g.advance(id).is_ok()) && g.advance(256).is_ok()
                };
                let g = compiler
                    .compile_no_tools(
                        Some(&env),
                        Some((ToolParserKind::HyArgumentTags, 0, String::new())),
                        None,
                    )
                    .unwrap();
                assert!(accepts_ids(&g, &encode("plan</think:opensource>Final answer.")));
                assert!(accepts_ids(&g, &encode("plan</think:opensource>")));
                assert!(!accepts_ids(
                    &g,
                    &encode(
                        "plan</think:opensource><tool_calls:opensource><tool_call:opensource>read<arg_key:opensource>p</arg_key:opensource><arg_value:opensource>a</arg_value:opensource></tool_call:opensource></tool_calls:opensource>"
                    ),
                ));
                assert!(!accepts_ids(
                    &g,
                    &encode("plan</think:opensource><tool_call:opensource>read</tool_call:opensource>"),
                ));
                assert!(!accepts_ids(
                    &g,
                    &encode("plan<tool_calls:opensource><tool_call:opensource>read</tool_call:opensource></tool_calls:opensource>"),
                ));
                assert!(!accepts_ids(
                    &g,
                    &encode("plan<tool_calls:opensource><tool_call:opensource>read</tool_call:opensource></tool_calls:opensource></think:opensource>Final answer."),
                ));
                if use_special_tags {
                    // Ordinary-byte `<tool_calls:opensource>` inside open reasoning must also be
                    // blocked when `<tool_calls:opensource>` is a special token.
                    let mut byte_smuggle: Vec<u32> =
                        "plan<tool_calls:opensource><tool_call:opensource>read</tool_call:opensource></tool_calls:opensource>"
                            .bytes()
                            .map(u32::from)
                            .collect();
                    byte_smuggle.extend(encode("</think:opensource>Final answer."));
                    assert!(!accepts_ids(&g, &byte_smuggle));
                    let mut literal_close: Vec<u32> =
                        "Quote </think:opensource> in thought.".bytes().map(u32::from).collect();
                    literal_close.extend(encode("</think:opensource>Final answer."));
                    assert!(accepts_ids(&g, &literal_close));
                }

                let cg = compiler
                    .compile_no_tools(
                        Some(&content_env),
                        Some((ToolParserKind::HyArgumentTags, 0, String::new())),
                        None,
                    )
                    .unwrap();
                assert!(accepts_ids(&cg, &encode("Final answer with <b>tags</b>.")));
                assert!(!accepts_ids(
                    &cg,
                    &encode("<tool_calls:opensource><tool_call:opensource>read</tool_call:opensource></tool_calls:opensource>"),
                ));
                assert!(!accepts_ids(
                    &cg,
                    &encode("<tool_call:opensource>read</tool_call:opensource>"),
                ));
            }
        }

        // 6. Predicate rejects ToolBody, TmlJson (handled by TmlFrameGuard), and missing envelope.
        let tool_body_env = OutputEnvelope {
            recipient: None,
            delimited_args: None,
            reasoning_end: None,
            tool: None,
            function: None,
            tool_ends_reasoning: false,
            tool_body_start: true,
            response: None,
            message_close: None,
        };
        assert!(!compiles_no_tool_choice(
            ToolParserKind::QwenCoder,
            Some(&tool_body_env),
            None,
        ));
        assert!(!compiles_no_tool_choice(
            ToolParserKind::HyArgumentTags,
            Some(&tool_body_env),
            None,
        ));
        assert!(!compiles_no_tool_choice(
            ToolParserKind::TmlJson,
            Some(&OutputEnvelope {
                tool_body_start: false,
                ..tool_body_env
            }),
            None,
        ));
        assert!(!compiles_no_tool_choice(
            ToolParserKind::DelimitedArgsJson,
            None,
            None,
        ));
    }

    #[test]
    fn strict_hy_argument_tags_enforces_schema_variants_and_roundtrips_with_parser() {
        use crate::model::contract::{ReasoningParser, ReasoningParserKind, ToolParser};
        use crate::output::tagged::{OutputConfig as TaggedConfig, OutputStart};
        use crate::output::{Event, Input, OutputConfig, OutputPipeline, Termination};

        let schema = json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["city", "count"],
            "properties": {
                "city": {"type": "string", "minLength": 2},
                "count": {"type": "integer", "minimum": 1, "maximum": 10}
            }
        });
        let strict_tool = json!({
            "type": "function",
            "function": {
                "name": "weather",
                "strict": true,
                "parameters": schema.clone()
            }
        });
        let free_tool = json!({
            "type": "function",
            "function": {
                "name": "notes",
                "parameters": {"type": "object", "properties": {"body": {"type": "string"}}}
            }
        });
        let custom_tool = json!({
            "type": "function",
            "function": {
                "name": "record_id",
                "parameters": {"type": "object", "properties": {"input": {"type": "string"}}, "required": ["input"]}
            }
        });
        let special_tags = [
            "<think:opensource>",
            "</think:opensource>",
            "<tool_calls:opensource>",
            "</tool_calls:opensource>",
            "<tool_call:opensource>",
            "</tool_call:opensource>",
            "<arg_key:opensource>",
            "</arg_key:opensource>",
            "<arg_value:opensource>",
            "</arg_value:opensource>",
        ];

        for use_special_tags in [false, true] {
            let tok = if use_special_tags {
                byte_tokenizer_with_special(&special_tags)
            } else {
                byte_tokenizer()
            };
            let control_tokens: Vec<(u32, String)> = if use_special_tags {
                [("<think:opensource>", "<think:opensource>"), ("</think:opensource>", "</think:opensource>")]
                    .into_iter()
                    .map(|(m, s)| (tok.token_to_id(m).unwrap(), s.to_owned()))
                    .collect()
            } else {
                vec![]
            };
            let compiler = GrammarCompiler::new(&tok, 320, &[256, 257], &control_tokens).unwrap();

            let encode = |wire: &str| -> Vec<u32> {
                if !use_special_tags {
                    return wire.bytes().map(u32::from).collect();
                }
                let mut ids = Vec::new();
                let mut rest = wire;
                while !rest.is_empty() {
                    let mut matched = false;
                    for marker in special_tags {
                        if let Some(after) = rest.strip_prefix(marker) {
                            ids.push(tok.token_to_id(marker).unwrap());
                            rest = after;
                            matched = true;
                            break;
                        }
                    }
                    if !matched {
                        ids.push(u32::from(rest.as_bytes()[0]));
                        rest = &rest[1..];
                    }
                }
                ids
            };

            let make_cfg = |start: OutputStart,
                            structured: bool,
                            terminal_markers: Vec<String>,
                            tools: Vec<Value>| {
                let mut syntax = crate::model::testing::metadata().frontend;
                syntax.tools = Some(ToolParser {
                    kind: ToolParserKind::HyArgumentTags,
                    wrapping_newlines: 0,
                    tag_separator: String::new(),
                    open: String::new(),
                    close: String::new(),
                    args_marker: String::new(),
                    call_id_marker: String::new(),
                });
                syntax.reasoning = Some(ReasoningParser {
                    kind: ReasoningParserKind::ThinkTags,
                    open: "<think:opensource>".into(),
                    close: "</think:opensource>".into(),
                    wrapping_newlines: 0,
                    terminal_markers,
                });
                OutputConfig {
                    syntax,
                    control_tokens: control_tokens.clone(),
                    content: TaggedConfig {
                        structured,
                        start,
                        tools,
                    },
                    structured_allows_tools: false,
                }
            };

            let check_tokens = |cfg: &OutputConfig,
                                answer: Option<AnswerConstraint<'_>>,
                                plan: &ToolGrammarPlan,
                                mut tokens: Vec<u32>,
                                label: &str,
                                accepted: bool| {
                let env = OutputPipeline::grammar_envelope(cfg).unwrap();
                let mut presented = cfg.clone();
                let mut grammar = compiler
                    .compile_presented_strict_tools(
                        answer,
                        Some(&env),
                        plan,
                        Some(&mut presented.content),
                    )
                    .unwrap();
                tokens.push(256);
                let rejection = tokens
                    .into_iter()
                    .enumerate()
                    .find_map(|(at, token)| grammar.advance(token).err().map(|e| (at, token, e)));
                if accepted {
                    assert!(
                        rejection.is_none(),
                        "special={use_special_tags} rejected valid {label:?}: {rejection:?}"
                    );
                    assert!(grammar.is_stopped());
                } else {
                    assert!(
                        rejection.is_some(),
                        "special={use_special_tags} accepted invalid {label:?}"
                    );
                }
            };
            let check = |cfg: &OutputConfig,
                         answer: Option<AnswerConstraint<'_>>,
                         plan: &ToolGrammarPlan,
                         wire: &str,
                         accepted: bool| {
                check_tokens(cfg, answer, plan, encode(wire), wire, accepted);
            };
            let decode_events = |cfg: OutputConfig, wire: &str| {
                let mut parser = OutputPipeline::new(cfg);
                let mut events = if use_special_tags {
                    let mut out = Vec::new();
                    for id in encode(wire) {
                        out.extend(parser.push(Input::Token(id)).unwrap());
                        if let Some((_, text)) = control_tokens.iter().find(|(cid, _)| *cid == id) {
                            out.extend(parser.push(Input::Text(text)).unwrap());
                        } else if let Some(marker) =
                            special_tags.iter().find(|m| tok.token_to_id(m) == Some(id))
                        {
                            out.extend(parser.push(Input::Text(marker)).unwrap());
                        } else {
                            let bytes = [id as u8];
                            out.extend(
                                parser
                                    .push(Input::Text(std::str::from_utf8(&bytes).unwrap()))
                                    .unwrap(),
                            );
                        }
                    }
                    out
                } else {
                    parser.push(Input::Text(wire)).unwrap()
                };
                events.extend(parser.finish(Termination::Eos).unwrap());
                events
            };
            let decode_calls = |cfg: OutputConfig, wire: &str| {
                decode_events(cfg, wire)
                    .into_iter()
                    .filter_map(|e| match e {
                        Event::ToolArguments { text, .. } => Some(text),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            };

            let paris = "<tool_call:opensource>weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource><arg_key:opensource>count</arg_key:opensource><arg_value:opensource>3</arg_value:opensource></tool_call:opensource>";
            let tokyo = "<tool_call:opensource>weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Tokyo</arg_value:opensource><arg_key:opensource>count</arg_key:opensource><arg_value:opensource>5</arg_value:opensource></tool_call:opensource>";

            let make_plan = |require_call: bool, single_call: bool| ToolGrammarPlan {
                tools: vec![StrictToolSpec {
                    name: "weather".into(),
                    bare_alias: None,
                    constraint: ToolConstraint::StrictSchema(&schema),
                }],
                syntax: Some((ToolParserKind::HyArgumentTags, 0, String::new())),
                dsml_token: None,
                allow_undeclared: false,
                require_call,
                single_call,
            };

            let cfg_reason = make_cfg(
                OutputStart::Reasoning,
                false,
                vec![],
                vec![strict_tool.clone()],
            );
            let plan_req = make_plan(true, false);
            let multi = format!(
                "plan</think:opensource><tool_calls:opensource>{paris}{tokyo}</tool_calls:opensource>"
            );
            check(&cfg_reason, None, &plan_req, &multi, true);
            assert_eq!(
                decode_calls(cfg_reason.clone(), &multi),
                vec![r#"{"city":"Paris","count":3}"#, r#"{"city":"Tokyo","count":5}"#]
            );
            let bare = format!("plan</think:opensource>Checking weather. {paris}");
            check(&cfg_reason, None, &plan_req, &bare, true);
            assert_eq!(
                decode_calls(cfg_reason.clone(), &bare),
                vec![r#"{"city":"Paris","count":3}"#]
            );
            check(
                &cfg_reason,
                None,
                &plan_req,
                "plan</think:opensource><tool_calls:opensource><tool_call:opensource>weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource><arg_key:opensource>count</arg_key:opensource><arg_value:opensource>99</arg_value:opensource></tool_call:opensource></tool_calls:opensource>",
                false,
            );
            check(
                &cfg_reason,
                None,
                &plan_req,
                "plan</think:opensource><tool_calls:opensource><tool_call:opensource>weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>P</arg_value:opensource><arg_key:opensource>count</arg_key:opensource><arg_value:opensource>3</arg_value:opensource></tool_call:opensource></tool_calls:opensource>",
                false,
            );
            check(
                &cfg_reason,
                None,
                &plan_req,
                "plan</think:opensource><tool_calls:opensource><tool_call:opensource>weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource></tool_call:opensource></tool_calls:opensource>",
                false,
            );
            check(
                &cfg_reason,
                None,
                &plan_req,
                "plan</think:opensource>plain prose only",
                false,
            );
            // Without `terminal_markers`, implicit reasoning-to-tool transition without `</think:opensource>` is rejected.
            let implicit_call = format!("plan<tool_calls:opensource>{paris}</tool_calls:opensource>");
            check(&cfg_reason, None, &plan_req, &implicit_call, false);

            // With `terminal_markers = ["<tool_calls:opensource>"]` (`tool_ends_reasoning = true`):
            // implicit reasoning-to-tool transition succeeds, explicit close succeeds, and invalid
            // `<tool_calls:opensource>` smuggled inside reasoning (special token OR ordinary bytes)
            // is rejected.
            let cfg_term = make_cfg(
                OutputStart::Reasoning,
                false,
                vec!["<tool_calls:opensource>".into()],
                vec![strict_tool.clone()],
            );
            assert!(OutputPipeline::grammar_envelope(&cfg_term).unwrap().tool_ends_reasoning);
            check(&cfg_term, None, &plan_req, &implicit_call, true);
            let implicit_events = decode_events(cfg_term.clone(), &implicit_call);
            let implicit_reasoning: String = implicit_events
                .iter()
                .filter_map(|e| match e {
                    Event::Reasoning(s) => Some(s.as_str()),
                    _ => None,
                })
                .collect();
            let implicit_args: Vec<&str> = implicit_events
                .iter()
                .filter_map(|e| match e {
                    Event::ToolArguments { text, .. } => Some(text.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(implicit_reasoning, "plan");
            assert_eq!(implicit_args, vec![r#"{"city":"Paris","count":3}"#]);
            check(&cfg_term, None, &plan_req, &multi, true);
            let bypass_wire = format!(
                "plan<tool_calls:opensource><tool_call:opensource>weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource><arg_key:opensource>count</arg_key:opensource><arg_value:opensource>99</arg_value:opensource></tool_call:opensource></tool_calls:opensource></think:opensource><tool_calls:opensource>{paris}</tool_calls:opensource>"
            );
            check(&cfg_term, None, &plan_req, &bypass_wire, false);
            if use_special_tags {
                // Even when `<tool_calls:opensource>` is a special token, ordinary-byte spelling
                // inside reasoning must be rejected because `ThinkReasoning` matches decoded text.
                let mut byte_smuggle: Vec<u32> =
                    "plan<tool_calls:opensource><tool_call:opensource>weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource><arg_key:opensource>count</arg_key:opensource><arg_value:opensource>99</arg_value:opensource></tool_call:opensource></tool_calls:opensource>"
                        .bytes()
                        .map(u32::from)
                        .collect();
                byte_smuggle.extend(encode(&format!(
                    "</think:opensource><tool_calls:opensource>{paris}</tool_calls:opensource>"
                )));
                check_tokens(
                    &cfg_term,
                    None,
                    &plan_req,
                    byte_smuggle,
                    "ordinary-byte tool_calls inside reasoning",
                    false,
                );
                // Token-gated `</think:opensource>` still allows literal ordinary-byte `</think:opensource>` inside thought.
                let mut literal_think_close: Vec<u32> =
                    "Quote </think:opensource> in thought.".bytes().map(u32::from).collect();
                literal_think_close.extend(encode(&format!(
                    "</think:opensource><tool_calls:opensource>{paris}</tool_calls:opensource>"
                )));
                check_tokens(
                    &cfg_term,
                    None,
                    &plan_req,
                    literal_think_close,
                    "literal </think:opensource> inside token-gated reasoning",
                    true,
                );
            }

            let plan_opt_single = make_plan(false, true);
            check(
                &cfg_reason,
                None,
                &plan_opt_single,
                "plan</think:opensource>Plain prose.",
                true,
            );
            check(
                &cfg_reason,
                None,
                &plan_opt_single,
                "plan</think:opensource>Use `<tool_calls:opensource>` as an example.",
                false,
            );
            check(
                &cfg_reason,
                None,
                &plan_opt_single,
                "plan</think:opensource>Use `<tool_call:opensource>foo` as an example.",
                false,
            );
            check(
                &cfg_reason,
                None,
                &plan_opt_single,
                &format!(
                    "plan</think:opensource>Sure. <tool_calls:opensource>{paris}</tool_calls:opensource>"
                ),
                true,
            );
            check(&cfg_reason, None, &plan_opt_single, &multi, false);
            check(
                &cfg_reason,
                None,
                &plan_opt_single,
                &format!("plan</think:opensource><tool_calls:opensource>{paris}</tool_calls:opensource><tool_calls:opensource>{tokyo}</tool_calls:opensource>"),
                false,
            );

            let cfg_content = make_cfg(
                OutputStart::Content,
                false,
                vec![],
                vec![strict_tool.clone()],
            );
            check(
                &cfg_content,
                None,
                &plan_req,
                &format!("<tool_calls:opensource>{paris}</tool_calls:opensource>"),
                true,
            );
            let cfg_tool_body = make_cfg(
                OutputStart::ToolBody,
                false,
                vec![],
                vec![strict_tool.clone()],
            );
            check(
                &cfg_tool_body,
                None,
                &plan_req,
                &format!("{paris}</tool_calls:opensource>"),
                true,
            );
            check(
                &cfg_tool_body,
                None,
                &plan_req,
                &format!("<tool_calls:opensource>{paris}</tool_calls:opensource>"),
                false,
            );

            let cfg_mixed = make_cfg(
                OutputStart::Content,
                false,
                vec![],
                vec![strict_tool.clone(), free_tool.clone(), custom_tool.clone()],
            );
            let plan_mixed = ToolGrammarPlan {
                tools: vec![
                    StrictToolSpec {
                        name: "weather".into(),
                        bare_alias: None,
                        constraint: ToolConstraint::StrictSchema(&schema),
                    },
                    StrictToolSpec {
                        name: "notes".into(),
                        bare_alias: None,
                        constraint: ToolConstraint::Free,
                    },
                    StrictToolSpec {
                        name: "record_id".into(),
                        bare_alias: None,
                        constraint: ToolConstraint::CustomGrammar {
                            syntax: "regex",
                            source: "^ID-[0-9]+$",
                        },
                    },
                ],
                syntax: Some((ToolParserKind::HyArgumentTags, 0, String::new())),
                dsml_token: None,
                allow_undeclared: true,
                require_call: true,
                single_call: false,
            };
            let mixed_wire = "<tool_calls:opensource><tool_call:opensource>notes<arg_key:opensource>body</arg_key:opensource><arg_value:opensource>hello</arg_value:opensource></tool_call:opensource><tool_call:opensource>record_id<arg_key:opensource>input</arg_key:opensource><arg_value:opensource>ID-42</arg_value:opensource></tool_call:opensource><tool_call:opensource>extra_fn<arg_key:opensource>k</arg_key:opensource><arg_value:opensource>42</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
            check(&cfg_mixed, None, &plan_mixed, mixed_wire, true);
            assert_eq!(
                decode_calls(cfg_mixed.clone(), mixed_wire),
                vec![r#"{"body":"hello"}"#, r#"{"input":"ID-42"}"#, r#"{"k":"42"}"#]
            );
            check(
                &cfg_mixed,
                None,
                &plan_mixed,
                "<tool_calls:opensource><tool_call:opensource>record_id<arg_key:opensource>input</arg_key:opensource><arg_value:opensource>ID-abc</arg_value:opensource></tool_call:opensource></tool_calls:opensource>",
                false,
            );
            check(
                &cfg_mixed,
                None,
                &plan_mixed,
                "<tool_calls:opensource><tool_call:opensource>notes<arg_key:opensource>body</arg_key:opensource><arg_value:opensource>unclosed</tool_call:opensource></tool_calls:opensource>",
                false,
            );

            let answer_schema = json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["ok"],
                "properties": {"ok": {"type": "boolean"}}
            });
            let cfg_struct = make_cfg(
                OutputStart::Content,
                true,
                vec![],
                vec![strict_tool.clone()],
            );
            let plan_struct = make_plan(false, false);
            check(
                &cfg_struct,
                Some(AnswerConstraint::Json(&answer_schema)),
                &plan_struct,
                r#"{"ok":true}"#,
                true,
            );
            check(
                &cfg_struct,
                Some(AnswerConstraint::Json(&answer_schema)),
                &plan_struct,
                &format!("<tool_calls:opensource>{paris}</tool_calls:opensource>"),
                true,
            );
            check(
                &cfg_struct,
                Some(AnswerConstraint::Json(&answer_schema)),
                &plan_struct,
                "not json or tool",
                false,
            );

            // `OutputStart::ToolBody` still validates `answer_constraint` without emitting an
            // unused `@answer` subgrammar.
            check(
                &cfg_tool_body,
                Some(AnswerConstraint::Json(&answer_schema)),
                &plan_req,
                &format!("{paris}</tool_calls:opensource>"),
                true,
            );
            let env_tool_body = OutputPipeline::grammar_envelope(&cfg_tool_body).unwrap();
            let invalid_answer_schema = json!({"$ref": "#/$defs/missing"});
            for bad_answer in [
                AnswerConstraint::Lark("start: \"ok\""),
                AnswerConstraint::Json(&invalid_answer_schema),
            ] {
                let Err(err) = compiler.compile_presented_strict_tools(
                    Some(bad_answer),
                    Some(&env_tool_body),
                    &plan_req,
                    None,
                ) else {
                    panic!("expected grammar admission error for invalid answer constraint under OutputStart::ToolBody");
                };
                assert!(
                    matches!(err, crate::Error::Admission(crate::AdmissionError::Grammar(_))),
                    "unexpected error for invalid answer constraint under OutputStart::ToolBody: {err:?}"
                );
            }

            // Empty tool plan without undeclared calls is rejected explicitly.
            let empty_plan = ToolGrammarPlan {
                tools: vec![],
                syntax: Some((ToolParserKind::HyArgumentTags, 0, String::new())),
                dsml_token: None,
                allow_undeclared: false,
                require_call: true,
                single_call: false,
            };
            let env = OutputPipeline::grammar_envelope(&cfg_content).unwrap();
            assert!(
                compiler
                    .compile_presented_strict_tools(None, Some(&env), &empty_plan, None)
                    .is_err()
            );
        }
    }

    #[test]
    fn argument_tag_free_tool_names_fail_closed() {
        use crate::model::contract::ToolParser;
        use crate::output::tagged::{OutputConfig as TaggedConfig, OutputStart};
        use crate::output::{OutputConfig, OutputPipeline};

        let schema = json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["city"],
            "properties": {
                "city": {"type": "string", "minLength": 1}
            }
        });
        let tok = byte_tokenizer();
        let compiler = GrammarCompiler::new(&tok, 320, &[256, 257], &[]).unwrap();
        let make_env = |kind: ToolParserKind| {
            let mut syntax = crate::model::testing::metadata().frontend;
            syntax.tools = Some(ToolParser {
                kind,
                wrapping_newlines: 0,
                tag_separator: String::new(),
                open: String::new(),
                close: String::new(),
                args_marker: String::new(),
                call_id_marker: String::new(),
            });
            syntax.reasoning = None;
            let cfg = OutputConfig {
                syntax,
                control_tokens: vec![],
                content: TaggedConfig {
                    structured: false,
                    start: OutputStart::Content,
                    tools: vec![],
                },
                structured_allows_tools: false,
            };
            OutputPipeline::grammar_envelope(&cfg).unwrap()
        };
        let hy_env = make_env(ToolParserKind::HyArgumentTags);

        // `ToolConstraint::Free` tool names and `bare_alias` values containing empty text, `<`,
        // `>`, or Unicode whitespace fail closed with `AdmissionError::Grammar` rather than
        // compiling markup that `starts_argument_call` classifies as prose.
        for bad_free_name in [
            "",
            "bad name",
            "bad<lt",
            "bad>gt",
            "bad\nnewline",
            "bad\u{00a0}nbsp",
        ] {
            let forced_bad = ToolGrammarPlan {
                tools: vec![StrictToolSpec {
                    name: bad_free_name.into(),
                    bare_alias: None,
                    constraint: ToolConstraint::Free,
                }],
                syntax: Some((ToolParserKind::HyArgumentTags, 0, String::new())),
                dsml_token: None,
                allow_undeclared: false,
                require_call: true,
                single_call: true,
            };
            let mixed_bad = ToolGrammarPlan {
                tools: vec![
                    StrictToolSpec {
                        name: "weather".into(),
                        bare_alias: None,
                        constraint: ToolConstraint::StrictSchema(&schema),
                    },
                    StrictToolSpec {
                        name: bad_free_name.into(),
                        bare_alias: None,
                        constraint: ToolConstraint::Free,
                    },
                ],
                syntax: Some((ToolParserKind::HyArgumentTags, 0, String::new())),
                dsml_token: None,
                allow_undeclared: false,
                require_call: false,
                single_call: false,
            };
            for bad_plan in [forced_bad, mixed_bad] {
                let Err(err) =
                    compiler.compile_presented_strict_tools(None, Some(&hy_env), &bad_plan, None)
                else {
                    panic!("expected grammar admission error for {bad_free_name:?}");
                };
                assert!(
                    matches!(err, crate::Error::Admission(crate::AdmissionError::Grammar(_))),
                    "unexpected error for bad free tool name {bad_free_name:?}: {err:?}"
                );
            }
        }

        for bad_alias in ["", "bad alias", "bad<lt", "bad>gt", "bad\nnewline"] {
            let bad_alias_plan = ToolGrammarPlan {
                tools: vec![StrictToolSpec {
                    name: "notes".into(),
                    bare_alias: Some(bad_alias.into()),
                    constraint: ToolConstraint::Free,
                }],
                syntax: Some((ToolParserKind::HyArgumentTags, 0, String::new())),
                dsml_token: None,
                allow_undeclared: false,
                require_call: true,
                single_call: true,
            };
            let Err(err) =
                compiler.compile_presented_strict_tools(None, Some(&hy_env), &bad_alias_plan, None)
            else {
                panic!("expected grammar admission error for bare_alias {bad_alias:?}");
            };
            assert!(
                matches!(err, crate::Error::Admission(crate::AdmissionError::Grammar(_))),
                "unexpected error for bad bare_alias {bad_alias:?}: {err:?}"
            );
        }

        // GLM argument-tag framing shares `compile_argument_tag_calls` and fails closed on the
        // same unparseable free tool names.
        let glm_env = make_env(ToolParserKind::GlmArgumentTags);
        let glm_bad_free = ToolGrammarPlan {
            tools: vec![StrictToolSpec {
                name: "bad name".into(),
                bare_alias: None,
                constraint: ToolConstraint::Free,
            }],
            syntax: Some((ToolParserKind::GlmArgumentTags, 0, String::new())),
            dsml_token: None,
            allow_undeclared: false,
            require_call: true,
            single_call: true,
        };
        let Err(err) =
            compiler.compile_presented_strict_tools(None, Some(&glm_env), &glm_bad_free, None)
        else {
            panic!("expected grammar admission error for GLM bad free tool name");
        };
        assert!(
            matches!(err, crate::Error::Admission(crate::AdmissionError::Grammar(_))),
            "unexpected error for GLM bad free tool name: {err:?}"
        );
    }
}
