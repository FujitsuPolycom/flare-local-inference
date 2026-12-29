/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Incremental think/tool envelopes with statically selected model payload syntax.

use super::{Event, Input, ModelOutput, Progress, ReasoningParser, Termination, ToolCallParser};
use crate::Result;
use serde_json::{Map, Value};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputStart {
    RecipientHeader,
    RecipientFrame,
    Content,
    Reasoning,
    ToolBody,
}

#[derive(Clone)]
pub struct OutputConfig {
    pub structured: bool,
    pub start: OutputStart,
    pub tools: Vec<Value>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Candidate {
    Complete(Vec<(String, String)>),
    InJsonString,
    /// Apparent closing tag appeared inside an open non-JSON argument value.
    IncompleteValue,
}

pub trait ToolDialect {
    const NAME: &'static str;
    const TRIM_NEWLINES: bool;
    const OPEN: &'static str;
    const CLOSE: &'static str;
    const FUNCTION: Option<(&'static str, &'static str)> = None;
    const TOOL_ENDS_REASONING: bool = false;
    /// True when the entire tool body is a single JSON value, so `TaggedTools` tracks
    /// JSON string boundaries incrementally in O(n) rather than rescanning from byte 0.
    const JSON_BODY: bool = false;
    fn parse(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>>;
    /// Evaluates whether `body` before a candidate closing tag completes a call,
    /// sits inside an open JSON string (`Candidate::InJsonString`), or sits inside
    /// an open non-JSON argument value (`Candidate::IncompleteValue`).
    fn parse_candidate(body: &str, tools: &[Value]) -> Result<Candidate> {
        Self::parse(body, tools).map(Candidate::Complete)
    }
    /// Advances linearly across an open non-JSON argument value after
    /// `Candidate::IncompleteValue`. Returns `Ok(advance)` when a value-ending
    /// boundary appears at `tail[..advance]` (resuming closer scanning at
    /// `tail[advance..]`), or `Err(safe_advance)` to advance `search_from` past
    /// bytes that cannot start a value-ending boundary and wait for more input.
    fn scan_value_end(_tail: &str) -> std::result::Result<usize, usize> {
        Ok(0)
    }
    /// Parse an unclosed call body at natural end-of-sequence (`Termination::Eos`).
    /// Accepts only structurally complete, self-delimited, non-strict calls.
    fn parse_eos(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>>;
    /// Whether text beginning with `OPEN` or the function opener starts a call
    /// rather than mentioning the tag in prose; `None` until more text decides.
    fn starts_call(_text: &str) -> Option<bool> {
        Some(true)
    }
}

pub struct ThinkReasoning<D: ToolDialect> {
    dialect: std::marker::PhantomData<D>,
    buffer: String,
    open: String,
    close: String,
    tool_open: String,
    trim_newlines: usize,
    tools: bool,
    trim_wrap: bool,
    tool_ends_reasoning: bool,
    tool_undecided: bool,
    finishing: bool,
    /// Delimiters with a token count only at `offsets`; other spellings are text.
    open_token: bool,
    close_token: bool,
    /// Ascending byte offsets, in the composer's concatenated text, where a
    /// delimiter token's text begins. Buffers hold plain text because tool dialects
    /// and logprob spans index it directly, so token identity sits beside the text
    /// instead of as an escaped sentinel in it. Every unparsed byte lies at or after
    /// `received` minus the three buffer lengths; offsets below that are dropped.
    offsets: Vec<usize>,
    /// Composer byte offset of the end of `buffer`.
    end: usize,
}
impl<D: ToolDialect> ThinkReasoning<D> {
    fn find_delimiter(&self, text: &str, start: usize, close: bool) -> Option<usize> {
        let (marker, token) = if close {
            (&self.close, self.close_token)
        } else {
            (&self.open, self.open_token)
        };
        if !token {
            return text.find(marker.as_str());
        }
        self.offsets
            .iter()
            .filter_map(|offset| offset.checked_sub(start))
            .find(|&at| {
                text.get(at..)
                    .is_some_and(|rest| rest.starts_with(marker.as_str()))
            })
    }
    fn without_open(&self, text: &str, start: usize) -> String {
        if !self.tool_ends_reasoning {
            return text.to_owned();
        }
        if !self.open_token {
            return text.replace(&self.open, "");
        }
        let mut kept = String::with_capacity(text.len());
        let mut from = 0;
        for at in self
            .offsets
            .iter()
            .filter_map(|offset| offset.checked_sub(start))
        {
            if at >= from
                && text
                    .get(at..)
                    .is_some_and(|rest| rest.starts_with(&self.open))
            {
                kept.push_str(&text[from..at]);
                from = at + self.open.len();
            }
        }
        kept.push_str(&text[from..]);
        kept
    }
}
impl<D: ToolDialect> ReasoningParser for ThinkReasoning<D> {
    fn push(&mut self, input: Input<'_>) -> Result<Progress> {
        let Input::Text(text) = input else {
            return Ok(Progress::default());
        };
        self.buffer.push_str(text);
        while self.trim_newlines > 0 && !self.buffer.is_empty() {
            if self.buffer.starts_with('\n') {
                self.buffer.remove(0);
                self.trim_newlines -= 1;
            } else {
                self.trim_newlines = 0;
            }
        }
        let start = self.end - self.buffer.len();
        let mut progress = Progress::default();
        let mut boundary = self
            .find_delimiter(&self.buffer, start, true)
            .map(|at| (at, self.close.len()));
        let mut undecided = None;
        if self.tools && self.tool_ends_reasoning && !self.tool_open.is_empty() {
            for (at, _) in self.buffer.match_indices(self.tool_open.as_str()) {
                if boundary.is_some_and(|(end, _)| end < at) {
                    break;
                }
                match D::starts_call(&self.buffer[at..]) {
                    Some(false) => continue,
                    None if !self.finishing => {
                        undecided = Some(at);
                        boundary = None;
                    }
                    _ => boundary = Some((at, 0)),
                }
                break;
            }
        }
        self.tool_undecided = undecided.is_some();
        if let Some((end, consumed)) = boundary {
            let text = &self.buffer[..end];
            let text = if self.trim_wrap {
                text.strip_suffix('\n').unwrap_or(text)
            } else {
                text
            };
            let text = self.without_open(text, start);
            if !text.is_empty() {
                progress.events.push(Event::Reasoning(text));
            }
            self.buffer.drain(..end + consumed);
            progress.remainder = Some(std::mem::take(&mut self.buffer));
        } else {
            // Token delimiters arrive whole; only the newline they would trim is held.
            let mut hold = if self.close_token {
                usize::from(self.trim_wrap && self.buffer.ends_with('\n'))
            } else {
                partial_marker(&self.buffer, &[&self.close, &format!("\n{}", self.close)])
            };
            if self.tool_ends_reasoning {
                if !self.open_token {
                    hold = hold.max(partial_marker(&self.buffer, &[&self.open]));
                }
                if self.tools && !self.tool_open.is_empty() {
                    hold = hold.max(partial_marker(&self.buffer, &[self.tool_open.as_str()]));
                }
            }
            if let Some(at) = undecided {
                let line = self.buffer[..at].trim_end_matches('\n').len();
                hold = hold.max(self.buffer.len() - line);
            }
            let visible = self.buffer.len() - hold;
            let text = self.without_open(&self.buffer[..visible], start);
            self.buffer.drain(..visible);
            if !text.is_empty() {
                progress.events.push(Event::Reasoning(text));
            }
        }
        Ok(progress)
    }
    fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
        let text = std::mem::take(&mut self.buffer);
        Ok(
            if text.is_empty()
                || matches!(cause, Termination::Cancelled | Termination::ExecutionError)
            {
                vec![]
            } else {
                vec![Event::Reasoning(text)]
            },
        )
    }
}

pub struct TaggedTools<D: ToolDialect> {
    dialect: std::marker::PhantomData<D>,
    buffer: String,
    close: String,
    search_from: usize,
    in_json_string: bool,
    in_value: bool,
    escaped: bool,
    confirmed: bool,
    outer_closed: bool,
    tools: Arc<[Value]>,
    index: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EosDecision {
    Omit,
    Reject,
    ParseEos,
}

fn advance_json_string(bytes: &[u8], in_string: &mut bool, escaped: &mut bool) {
    for &b in bytes {
        if *escaped {
            *escaped = false;
        } else if *in_string && b == b'\\' {
            *escaped = true;
        } else if b == b'"' {
            *in_string = !*in_string;
        }
    }
}

fn miss_search_cursor(buffer: &str, search_from: usize, max_close: usize) -> usize {
    let idx = crate::floor_char_boundary(
        buffer,
        buffer.len().saturating_sub(max_close.saturating_sub(1)),
    );
    search_from.max(idx)
}

fn select_candidate(
    outer: Option<usize>,
    outer_len: usize,
    inner: Option<usize>,
    inner_len: usize,
) -> Option<(usize, usize, bool)> {
    let mut candidate = outer.map(|at| (at, at + outer_len, true));
    if let Some(at) = inner
        && candidate.is_none_or(|(end, _, _)| at < end)
    {
        candidate = Some((at + inner_len, at + inner_len, false));
    }
    candidate
}

impl<D: ToolDialect> TaggedTools<D> {
    fn eos_decision(&self, cause: Termination) -> EosDecision {
        if matches!(
            cause,
            Termination::Cancelled
                | Termination::ExecutionError
                | Termination::UserStop
                | Termination::ProtocolStop
                | Termination::OutputLimit
        ) {
            EosDecision::Omit
        } else if !self.confirmed || self.in_json_string || self.in_value {
            EosDecision::Reject
        } else {
            EosDecision::ParseEos
        }
    }
    fn emit_calls(&self, calls: Vec<(String, String)>) -> Vec<Event> {
        let mut events = Vec::with_capacity(calls.len() * 3);
        for (offset, (name, arguments)) in calls.into_iter().enumerate() {
            let index = self.index + offset;
            events.push(Event::ToolBegin {
                index,
                name,
                id: None,
            });
            events.push(Event::ToolArguments {
                index,
                text: arguments,
            });
            events.push(Event::ToolEnd { index });
        }
        events
    }
    fn incomplete_error() -> crate::Error {
        let mut message = String::with_capacity(21 + D::NAME.len());
        message.push_str("incomplete ");
        message.push_str(D::NAME);
        message.push_str(" tool call");
        message.into()
    }
}
impl<D: ToolDialect> ToolCallParser for TaggedTools<D> {
    fn push(&mut self, input: Input<'_>) -> Result<Progress> {
        let Input::Text(text) = input else {
            return Ok(Progress::default());
        };
        self.buffer.push_str(text);
        if self.buffer.len() > 1024 * 1024 {
            return Err("tool call exceeds the 1 MiB parser bound".into());
        }
        let calls = loop {
            if self.in_json_string {
                while self.search_from < self.buffer.len() {
                    let b = self.buffer.as_bytes()[self.search_from];
                    self.search_from += 1;
                    if self.escaped {
                        self.escaped = false;
                    } else if b == b'\\' {
                        self.escaped = true;
                    } else if b == b'"' {
                        self.in_json_string = false;
                        break;
                    }
                }
                if self.in_json_string {
                    return Ok(Progress::default());
                }
            }
            if self.in_value {
                match D::scan_value_end(&self.buffer[self.search_from..]) {
                    Ok(advance) => {
                        self.search_from += advance;
                        self.in_value = false;
                    }
                    Err(advance) => {
                        self.search_from += advance;
                        return Ok(Progress::default());
                    }
                }
            }
            let tail = &self.buffer[self.search_from..];
            let (inner, inner_len) = match D::FUNCTION {
                Some((_, close)) => (tail.find(close), close.len()),
                None => (None, 0),
            };
            let Some((end, consumed, outer_closed)) = select_candidate(
                tail.find(self.close.as_str()),
                self.close.len(),
                inner,
                inner_len,
            ) else {
                let next = miss_search_cursor(
                    &self.buffer,
                    self.search_from,
                    self.close.len().max(inner_len),
                );
                if D::JSON_BODY && next > self.search_from {
                    advance_json_string(
                        &self.buffer.as_bytes()[self.search_from..next],
                        &mut self.in_json_string,
                        &mut self.escaped,
                    );
                }
                self.search_from = next;
                if self.in_json_string {
                    continue;
                }
                return Ok(Progress::default());
            };
            let prev = self.search_from;
            let end = prev + end;
            self.search_from = prev + consumed;
            if D::JSON_BODY {
                advance_json_string(
                    &self.buffer.as_bytes()[prev..end],
                    &mut self.in_json_string,
                    &mut self.escaped,
                );
                if self.in_json_string {
                    // Advance across the skipped delimiter bytes too so `(in_json_string, escaped)`
                    // remains exact at `self.search_from` even if `self.close` contains `\` or `"`.
                    advance_json_string(
                        &self.buffer.as_bytes()[end..self.search_from],
                        &mut self.in_json_string,
                        &mut self.escaped,
                    );
                    continue;
                }
            }
            match D::parse_candidate(&self.buffer[..end], &self.tools)? {
                Candidate::Complete(calls) => {
                    self.buffer.drain(..self.search_from);
                    self.search_from = 0;
                    self.in_json_string = false;
                    self.in_value = false;
                    self.escaped = false;
                    self.outer_closed = outer_closed;
                    break calls;
                }
                Candidate::InJsonString => self.in_json_string = true,
                Candidate::IncompleteValue => self.in_value = true,
            }
        };
        Ok(Progress {
            events: self.emit_calls(calls),
            remainder: Some(std::mem::take(&mut self.buffer)),
        })
    }
    fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
        let decision = self.eos_decision(cause);
        let body = std::mem::take(&mut self.buffer);
        self.search_from = 0;
        self.in_json_string = false;
        self.in_value = false;
        self.escaped = false;
        match decision {
            EosDecision::Omit => Ok(vec![]),
            EosDecision::Reject => Err(Self::incomplete_error()),
            EosDecision::ParseEos => {
                let calls = D::parse_eos(&body, &self.tools)?;
                Ok(self.emit_calls(calls))
            }
        }
    }
}

enum Mode {
    Verbatim,
    Content,
    Reasoning,
    Tool,
}

pub struct TaggedOutput<D: ToolDialect> {
    received: usize,
    spans: Vec<Option<std::ops::Range<usize>>>,
    reasoning_enabled: bool,
    initial_close: bool,
    mode: Mode,
    structured: bool,
    outer_tool_pending: bool,
    buffer: String,
    trim_newlines: usize,
    tools: Arc<[Value]>,
    tool_open: String,
    tool_close: String,
    reasoning: ThinkReasoning<D>,
    tool: Option<TaggedTools<D>>,
    calls: usize,
    finishing: bool,
    delimiter_tokens: Vec<(u32, String)>,
    pending_delimiters: VecDeque<String>,
    pending_text: String,
}
impl<D: ToolDialect> TaggedOutput<D> {
    pub fn reasoning_open(&self) -> bool {
        matches!(self.mode, Mode::Reasoning) && !self.reasoning.tool_undecided
    }

    /// Override the tool envelope delimiters for dialects whose tags come from the contract.
    pub fn with_tool_delimiters(mut self, open: &str, close: &str) -> Self {
        self.tool_open = open.to_owned();
        self.tool_close = close.to_owned();
        self.reasoning.tool_open = open.to_owned();
        if let Some(tool) = &mut self.tool {
            tool.close = close.to_owned();
        }
        self
    }

    /// `control_tokens` lists delimiters that occupy one tokenizer token; those
    /// count only where generated as that token.
    pub fn with_reasoning(
        mut self,
        syntax: Option<&crate::model::contract::ReasoningParser>,
        control_tokens: &[(u32, String)],
    ) -> Self {
        self.reasoning_enabled = syntax.is_some();
        if let Some(syntax) = syntax {
            self.reasoning.open.clone_from(&syntax.open);
            self.reasoning.close.clone_from(&syntax.close);
            self.initial_close = matches!(self.mode, Mode::Content)
                && syntax.kind == crate::model::contract::ReasoningParserKind::MmThink;
            self.delimiter_tokens = control_tokens
                .iter()
                .filter(|(_, marker)| *marker == syntax.open || *marker == syntax.close)
                .cloned()
                .collect();
            self.reasoning.open_token =
                self.delimiter_tokens.iter().any(|(_, m)| *m == syntax.open);
            self.reasoning.close_token = self
                .delimiter_tokens
                .iter()
                .any(|(_, m)| *m == syntax.close);
        }
        self.reasoning.trim_wrap = syntax.is_some_and(|s| s.wrapping_newlines > 0);
        self.reasoning.tool_ends_reasoning = !self.tool_open.is_empty()
            && syntax.is_some_and(|s| s.terminal_markers.iter().any(|m| m == &self.tool_open));
        self
    }
}
impl<D: ToolDialect> ModelOutput for TaggedOutput<D> {
    type Config = OutputConfig;
    fn new(config: OutputConfig) -> Self {
        let tools = !config.tools.is_empty();
        let definitions: Arc<[Value]> = config.tools.into();
        Self {
            received: 0,
            spans: vec![],
            reasoning_enabled: true,
            initial_close: false,
            mode: match config.start {
                OutputStart::Content
                | OutputStart::RecipientHeader
                | OutputStart::RecipientFrame => Mode::Content,
                OutputStart::Reasoning => Mode::Reasoning,
                OutputStart::ToolBody => Mode::Tool,
            },
            structured: config.structured,
            outer_tool_pending: false,
            buffer: String::new(),
            trim_newlines: 0,
            tools: definitions.clone(),
            tool_open: D::OPEN.to_owned(),
            tool_close: D::CLOSE.to_owned(),
            reasoning: ThinkReasoning {
                buffer: String::new(),
                open: "<think>".into(),
                close: "</think>".into(),
                tool_open: D::OPEN.to_owned(),
                trim_newlines: 0,
                tools,
                trim_wrap: D::TRIM_NEWLINES,
                tool_ends_reasoning: D::TOOL_ENDS_REASONING,
                tool_undecided: false,
                finishing: false,
                dialect: std::marker::PhantomData,
                open_token: false,
                close_token: false,
                offsets: vec![],
                end: 0,
            },
            tool: (config.start == OutputStart::ToolBody).then(|| TaggedTools {
                dialect: std::marker::PhantomData,
                buffer: String::new(),
                close: D::CLOSE.to_owned(),
                search_from: 0,
                in_json_string: false,
                in_value: false,
                escaped: false,
                confirmed: true,
                outer_closed: false,
                tools: definitions,
                index: 0,
            }),
            calls: 0,
            finishing: false,
            delimiter_tokens: vec![],
            pending_delimiters: VecDeque::new(),
            pending_text: String::new(),
        }
    }
    #[cfg(feature = "server")]
    fn grammar_envelope(config: &Self::Config) -> Option<crate::grammar::OutputEnvelope> {
        Some(crate::grammar::OutputEnvelope {
            recipient: None,
            delimited_args: None,
            reasoning_end: (config.start == OutputStart::Reasoning).then_some("</think>".into()),
            tool: (!config.tools.is_empty()).then_some((D::OPEN.into(), D::CLOSE.into())),
            function: D::FUNCTION,
            tool_ends_reasoning: D::TOOL_ENDS_REASONING,
            response: None,
            message_close: None,
            tool_body_start: config.start == OutputStart::ToolBody,
        })
    }
    fn content_spans(&self) -> Vec<Option<std::ops::Range<usize>>> {
        self.spans.clone()
    }
    fn consumed_bytes(&self) -> usize {
        // Nested reasoning/tool buffers cannot become content, even before their close marker.
        self.received - self.buffer.len()
    }
    fn push(&mut self, input: Input<'_>) -> Result<Vec<Event>> {
        self.spans.clear();
        let text = match input {
            Input::Token(token) => {
                if let Some((_, marker)) = self.delimiter_tokens.iter().find(|(id, _)| *id == token)
                {
                    self.pending_delimiters.push_back(marker.clone());
                    return Ok(vec![]);
                }
                return match self.mode {
                    Mode::Reasoning => self.reasoning.push(input).map(|p| p.events),
                    Mode::Tool => self.tool.as_mut().unwrap().push(input).map(|p| p.events),
                    _ => Ok(vec![]),
                };
            }
            Input::Text(text) => text,
        };
        // A token precedes its text, possibly by several pushes.
        self.pending_text.push_str(text);
        let mut output = Vec::new();
        while let Some(marker) = self.pending_delimiters.front() {
            let Some(at) = self.pending_text.find(marker.as_str()) else {
                let visible =
                    self.pending_text.len() - partial_marker(&self.pending_text, &[marker]);
                let text: String = self.pending_text.drain(..visible).collect();
                output.extend(self.parse(&text)?);
                return Ok(output);
            };
            let end = at + marker.len();
            self.reasoning.offsets.push(self.received + at);
            self.pending_delimiters.pop_front();
            let text: String = self.pending_text.drain(..end).collect();
            output.extend(self.parse(&text)?);
        }
        let text = std::mem::take(&mut self.pending_text);
        output.extend(self.parse(&text)?);
        let unparsed = self.buffer.len()
            + self.reasoning.buffer.len()
            + self.tool.as_ref().map_or(0, |tool| tool.buffer.len());
        let floor = self.received.saturating_sub(unparsed);
        self.reasoning.offsets.retain(|&offset| offset >= floor);
        Ok(output)
    }
    fn finish(&mut self, cause: Termination) -> Result<Vec<Event>> {
        self.pending_delimiters.clear();
        if matches!(cause, Termination::Cancelled | Termination::ExecutionError) {
            self.pending_text.clear();
            self.buffer.clear();
            return match self.mode {
                Mode::Reasoning => self.reasoning.finish(cause),
                Mode::Tool => self.tool.as_mut().unwrap().finish(cause),
                _ => Ok(vec![]),
            };
        }
        self.finishing = true;
        self.reasoning.finishing = true;
        let mut output = self.push(Input::Text(""))?;
        match self.mode {
            Mode::Reasoning => output.extend(self.reasoning.finish(cause)?),
            Mode::Tool => {
                let events = self.tool.as_mut().unwrap().finish(cause)?;
                self.calls += events
                    .iter()
                    .filter(|event| matches!(event, Event::ToolBegin { .. }))
                    .count();
                output.extend(events);
            }
            _ => {
                let start = self.received - self.buffer.len();
                let text = std::mem::take(&mut self.buffer);
                if !text.is_empty() {
                    self.spans.push(Some(start..start + text.len()));
                    output.push(Event::Content(text));
                }
            }
        }
        Ok(output)
    }
}

impl<D: ToolDialect> TaggedOutput<D> {
    fn parse(&mut self, text: &str) -> Result<Vec<Event>> {
        self.received += text.len();
        self.buffer.push_str(text);
        let mut output = Vec::new();
        loop {
            while self.trim_newlines > 0 {
                if self.buffer.is_empty() {
                    return Ok(output);
                }
                if self.buffer.starts_with('\n') {
                    self.buffer.remove(0);
                    self.trim_newlines -= 1;
                } else {
                    self.trim_newlines = 0;
                }
            }
            match self.mode {
                Mode::Verbatim => {
                    let start = self.received - self.buffer.len();
                    let text = std::mem::take(&mut self.buffer);
                    if !text.is_empty() {
                        self.spans.push(Some(start..start + text.len()));
                        output.push(Event::Content(text));
                    }
                    return Ok(output);
                }
                Mode::Reasoning | Mode::Tool => {
                    let text = std::mem::take(&mut self.buffer);
                    let reasoning = matches!(self.mode, Mode::Reasoning);
                    let progress = if reasoning {
                        self.reasoning.end = self.received;
                        self.reasoning.push(Input::Text(&text))?
                    } else {
                        self.tool.as_mut().unwrap().push(Input::Text(&text))?
                    };
                    self.calls += progress
                        .events
                        .iter()
                        .filter(|event| matches!(event, Event::ToolBegin { .. }))
                        .count();
                    output.extend(progress.events);
                    let Some(remainder) = progress.remainder else {
                        return Ok(output);
                    };
                    self.buffer = remainder;
                    self.mode = Mode::Content;
                    if reasoning {
                        self.trim_newlines = if self.reasoning.trim_wrap { 2 } else { 0 };
                    } else {
                        let outer_closed =
                            self.tool.as_ref().is_some_and(|tool| tool.outer_closed);
                        self.tool = None;
                        self.outer_tool_pending = D::FUNCTION.is_some() && !outer_closed;
                    }
                }
                Mode::Content => {
                    if self.initial_close {
                        let start = self.received - self.buffer.len();
                        if self.buffer.is_empty()
                            || (!self.reasoning.close_token
                                && self.reasoning.close.starts_with(&self.buffer)
                                && self.buffer.len() < self.reasoning.close.len())
                        {
                            return Ok(output);
                        }
                        self.initial_close = false;
                        if self.reasoning.find_delimiter(&self.buffer, start, true) == Some(0) {
                            self.buffer.drain(..self.reasoning.close.len());
                            continue;
                        }
                    }
                    if self.outer_tool_pending {
                        let text = self.buffer.trim_start();
                        if text.is_empty()
                            || (self.tool_close.starts_with(text) && text.len() < self.tool_close.len())
                            || D::FUNCTION.is_some_and(|(open, _)| {
                                open.starts_with(text) && text.len() < open.len()
                            })
                        {
                            return Ok(output);
                        }
                        self.outer_tool_pending = false;
                        if !self.tool_close.is_empty() && text.starts_with(self.tool_close.as_str()) {
                            let at = self.buffer.find(self.tool_close.as_str()).unwrap();
                            self.buffer.drain(..at + self.tool_close.len());
                            continue;
                        }
                        if D::FUNCTION.is_some_and(|(open, _)| text.starts_with(open)) {
                            let whitespace = self.buffer.len() - text.len();
                            self.buffer.drain(..whitespace);
                        }
                    }
                    let start = self.received - self.buffer.len();
                    if self.structured {
                        let text = self.buffer.trim_start();
                        if text.is_empty() {
                            return Ok(output);
                        }
                        let markers = [
                            self.tool_open.as_str(),
                            self.tool_close.as_str(),
                            D::FUNCTION.map_or(self.tool_open.as_str(), |(open, _)| open),
                            if self.reasoning.close_token {
                                ""
                            } else {
                                self.reasoning.close.as_str()
                            },
                        ];
                        let control = markers
                            .iter()
                            .filter(|marker| !marker.is_empty())
                            .any(|marker| text.starts_with(marker) || marker.starts_with(text))
                            || (self.reasoning.close_token
                                && self.reasoning.find_delimiter(&self.buffer, start, true)
                                    == Some(self.buffer.len() - text.len()));
                        if !control {
                            self.mode = Mode::Verbatim;
                            continue;
                        }
                    }
                    // Reasoning consumes the first close delimiter. A later one that
                    // arrives as its delimiter token is protocol markup as well, so it
                    // is dropped instead of becoming answer text. An opener before it
                    // takes precedence because that envelope owns the delimiter.
                    if (self.reasoning.tool_ends_reasoning || self.reasoning.close_token)
                        && let Some(at) = self.reasoning.find_delimiter(&self.buffer, start, true)
                    {
                        let earlier = self
                            .reasoning
                            .find_delimiter(&self.buffer, start, false)
                            .is_some_and(|opener| opener < at)
                            || (!self.tools.is_empty()
                                && [
                                    self.tool_open.as_str(),
                                    D::FUNCTION.map_or(self.tool_open.as_str(), |(open, _)| open),
                                ]
                                .iter()
                                .filter(|marker| !marker.is_empty())
                                .flat_map(|marker| self.buffer[..at].match_indices(marker))
                                .any(|(open, _)| {
                                    D::starts_call(&self.buffer[open..]) != Some(false)
                                }));
                        if !earlier {
                            let prefix: String = self.buffer.drain(..at).collect();
                            self.buffer.drain(..self.reasoning.close.len());
                            if !prefix.is_empty() {
                                self.spans.push(Some(start..start + prefix.len()));
                                output.push(Event::Content(prefix));
                            }
                            continue;
                        }
                    }
                    let mut marker = self
                        .reasoning_enabled
                        .then(|| self.reasoning.find_delimiter(&self.buffer, start, false))
                        .flatten()
                        .map(|at| (at, false));
                    let mut bare_function = false;
                    let mut confirmed = true;
                    let mut undecided = None;
                    if !self.tools.is_empty() && !self.tool_open.is_empty() {
                        let mut openers: Vec<_> = self
                            .buffer
                            .match_indices(self.tool_open.as_str())
                            .chain(
                                D::FUNCTION
                                    .into_iter()
                                    .flat_map(|(open, _)| self.buffer.match_indices(open)),
                            )
                            .collect();
                        openers.sort_unstable();
                        for (at, opener) in openers {
                            if marker.is_some_and(|(first, _)| first < at) {
                                break;
                            }
                            match D::starts_call(&self.buffer[at..]) {
                                Some(false) => continue,
                                None if !self.finishing => undecided = Some(at),
                                decision => {
                                    marker = Some((at, true));
                                    bare_function = opener != self.tool_open.as_str();
                                    confirmed = decision == Some(true);
                                }
                            }
                            break;
                        }
                    }
                    if let Some((at, tool)) = marker {
                        let prefix = &self.buffer[..at];
                        let prefix = if tool && D::TRIM_NEWLINES {
                            if self.calls == 0 {
                                prefix.strip_suffix("\n\n").unwrap_or(prefix)
                            } else {
                                prefix.strip_suffix('\n').unwrap_or(prefix)
                            }
                        } else {
                            prefix
                        };
                        if !prefix.is_empty() {
                            let start = self.received - self.buffer.len();
                            self.spans.push(Some(start..start + prefix.len()));
                            output.push(Event::Content(prefix.to_owned()));
                        }
                        self.buffer.drain(
                            ..at + if bare_function {
                                0
                            } else if tool {
                                self.tool_open.len()
                            } else {
                                self.reasoning.open.len()
                            },
                        );
                        self.mode = if tool { Mode::Tool } else { Mode::Reasoning };
                        if tool {
                            self.tool = Some(TaggedTools {
                                dialect: std::marker::PhantomData,
                                buffer: String::new(),
                                close: self.tool_close.clone(),
                                search_from: 0,
                                in_json_string: false,
                                in_value: false,
                                escaped: false,
                                confirmed,
                                outer_closed: false,
                                tools: self.tools.clone(),
                                index: self.calls,
                            });
                        } else {
                            self.reasoning = ThinkReasoning {
                                dialect: std::marker::PhantomData,
                                buffer: String::new(),
                                open: self.reasoning.open.clone(),
                                close: self.reasoning.close.clone(),
                                tool_open: self.tool_open.clone(),
                                trim_newlines: u8::from(self.reasoning.trim_wrap) as usize,
                                trim_wrap: self.reasoning.trim_wrap,
                                tool_ends_reasoning: self.reasoning.tool_ends_reasoning,
                                tool_undecided: false,
                                tools: !self.tools.is_empty(),
                                finishing: self.finishing,
                                open_token: self.reasoning.open_token,
                                close_token: self.reasoning.close_token,
                                offsets: std::mem::take(&mut self.reasoning.offsets),
                                end: self.received,
                            };
                        }
                    } else {
                        let newline = format!("\n{}", self.tool_open);
                        let double_newline = format!("\n\n{}", self.tool_open);
                        let mut markers = vec![];
                        if self.reasoning_enabled && !self.reasoning.open_token {
                            markers.push(self.reasoning.open.as_str());
                        }
                        if !self.tools.is_empty() && !self.tool_open.is_empty() {
                            markers.extend([self.tool_open.as_str(), &double_newline, &newline]);
                        }
                        let mut hold = partial_marker(&self.buffer, &markers);
                        if self.reasoning.tool_ends_reasoning && !self.reasoning.close_token {
                            hold = hold.max(partial_marker(
                                &self.buffer,
                                &[self.reasoning.close.as_str()],
                            ));
                        }
                        if !self.tools.is_empty()
                            && let Some((open, _)) = D::FUNCTION
                        {
                            hold = hold.max(partial_marker(
                                &self.buffer,
                                &[open, self.tool_close.as_str()],
                            ));
                        }
                        if let Some(at) = undecided {
                            hold = hold.max(
                                self.buffer.len() - self.buffer[..at].trim_end_matches('\n').len(),
                            );
                        }
                        let start = self.received - self.buffer.len();
                        let text: String = self.buffer.drain(..self.buffer.len() - hold).collect();
                        if !text.is_empty() {
                            self.spans.push(Some(start..start + text.len()));
                            output.push(Event::Content(text));
                        }
                        return Ok(output);
                    }
                }
            }
        }
    }
}

pub(super) fn partial_marker(text: &str, markers: &[&str]) -> usize {
    let mut best = 0;
    for marker in markers {
        let mut len = text.len().min(marker.len().saturating_sub(1));
        while len > best {
            if marker.is_char_boundary(len) && text.ends_with(&marker[..len]) {
                best = len;
                break;
            }
            len -= 1;
        }
    }
    best
}

/// Insertion-ordered argument map that preserves raw JSON tokens.
pub(super) struct RawArguments(Vec<(String, Box<serde_json::value::RawValue>)>);

impl RawArguments {
    pub(super) fn new() -> Self {
        Self(Vec::new())
    }
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub(super) fn contains_key(&self, key: &str) -> bool {
        self.0.iter().any(|(k, _)| k == key)
    }
    pub(super) fn insert(&mut self, key: String, value: Box<serde_json::value::RawValue>) {
        self.0.push((key, value));
    }
    pub(super) fn insert_value(&mut self, key: String, value: &Value) -> Result<()> {
        let raw = serde_json::value::to_raw_value(value).map_err(|error| {
            crate::FrontendError::Input(crate::Failure::caused_by(error.to_string(), error))
        })?;
        self.0.push((key, raw));
        Ok(())
    }
    pub(super) fn to_json_string(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|error| {
            crate::FrontendError::Input(crate::Failure::caused_by(error.to_string(), error)).into()
        })
    }
}

impl serde::Serialize for RawArguments {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (k, v) in &self.0 {
            map.serialize_entry(k, v)?;
        }
        map.end()
    }
}

pub(super) const MAX_SCHEMA_DEPTH: usize = 128;
pub(super) const MAX_SCHEMA_WORK: usize = 32_768;
const MAX_CALL_SCHEMA_WORK: usize = MAX_SCHEMA_WORK * 32;
pub(super) const COMBINERS: [(&str, bool); 3] =
    [("allOf", true), ("anyOf", false), ("oneOf", false)];
const OBJ_KEYS: [&str; 4] = [
    "properties",
    "additionalProperties",
    "patternProperties",
    "required",
];
const ARR_KEYS: [&str; 3] = ["items", "prefixItems", "additionalItems"];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct TypeMask(pub(super) u8);
impl TypeMask {
    pub(super) const NULL: u8 = 1 << 0;
    pub(super) const BOOL: u8 = 1 << 1;
    pub(super) const INT: u8 = 1 << 2;
    pub(super) const NUM: u8 = 1 << 3;
    pub(super) const STR: u8 = 1 << 4;
    pub(super) const ARR: u8 = 1 << 5;
    pub(super) const OBJ: u8 = 1 << 6;
    pub(super) const ALL: u8 = 0x7f;

    pub(super) fn from_name(name: &str) -> u8 {
        match name {
            "null" => Self::NULL,
            "boolean" => Self::BOOL,
            "integer" => Self::INT,
            "number" => Self::INT | Self::NUM,
            "string" => Self::STR,
            "array" => Self::ARR,
            "object" => Self::OBJ,
            _ => 0,
        }
    }
    pub(super) fn from_value(v: &Value) -> u8 {
        match v {
            Value::Null => Self::NULL,
            Value::Bool(_) => Self::BOOL,
            Value::Number(n) if is_json_integer(n) => Self::INT,
            Value::Number(_) => Self::NUM,
            Value::String(_) => Self::STR,
            Value::Array(_) => Self::ARR,
            Value::Object(_) => Self::OBJ,
        }
    }
    pub(super) fn local(obj: &Map<String, Value>) -> u8 {
        let mut mask = match obj.get("type") {
            Some(Value::String(k)) => Self::from_name(k),
            Some(Value::Array(ks)) => ks
                .iter()
                .filter_map(Value::as_str)
                .fold(0, |a, k| a | Self::from_name(k)),
            _ => Self::ALL,
        };
        if let Some(c) = obj.get("const") {
            mask &= Self::from_value(c);
        }
        if let Some(vs) = obj.get("enum").and_then(Value::as_array) {
            mask &= vs.iter().fold(0, |a, v| a | Self::from_value(v));
        }
        mask
    }
    pub(super) fn with_implicit(mask: u8, obj: &Map<String, Value>) -> u8 {
        if mask != Self::ALL
            || obj.contains_key("type")
            || obj.contains_key("const")
            || obj.contains_key("enum")
            || obj.contains_key("$ref")
            || COMBINERS.iter().any(|(k, _)| obj.contains_key(*k))
        {
            return mask;
        }
        let mut imp = 0;
        if OBJ_KEYS.iter().any(|k| obj.contains_key(*k)) {
            imp |= Self::OBJ;
        }
        if ARR_KEYS.iter().any(|k| obj.contains_key(*k)) {
            imp |= Self::ARR;
        }
        if imp != 0 { imp } else { mask }
    }
}

/// JSON Schema 2020-12 section 6.1.1 treats finite numbers with zero fraction as integers.
pub(super) fn is_json_integer(n: &serde_json::Number) -> bool {
    n.is_i64()
        || n.is_u64()
        || n.as_f64()
            .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
}

fn hex_digit(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Decodes RFC 6901 section 6 URI fragment percent-encoding without allocating when absent.
fn decode_fragment_pointer(raw: &str) -> Option<std::borrow::Cow<'_, str>> {
    if !raw.contains('%') {
        return Some(std::borrow::Cow::Borrowed(raw));
    }
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return None;
            }
            let hi = hex_digit(bytes[i + 1])?;
            let lo = hex_digit(bytes[i + 2])?;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok().map(std::borrow::Cow::Owned)
}

/// Resolves a same-document JSON Pointer `$ref` (`"#"`, `"#/$defs/..."`, `"#/definitions/..."`,
/// etc.) against `root` per RFC 6901 section 6. External URIs, anchors, malformed percent or
/// `~0`/`~1` escapes, and non-schema targets return `None`.
pub(super) fn resolve_local_ref<'a>(root: &'a Value, reference: &str) -> Option<&'a Value> {
    let decoded = decode_fragment_pointer(reference.strip_prefix('#')?)?;
    let pointer = decoded.as_ref();
    if !pointer.is_empty() && !pointer.starts_with('/') {
        return None;
    }
    let mut chars = pointer.chars();
    while let Some(ch) = chars.next() {
        if ch == '~' && !matches!(chars.next(), Some('0' | '1')) {
            return None;
        }
    }
    root.pointer(pointer)
        .filter(|target| target.is_object() || target.is_boolean())
}

pub(super) fn ref_target<'a>(schema: &'a Value, root: Option<&'a Value>) -> Option<&'a Value> {
    resolve_local_ref(root?, schema.get("$ref")?.as_str()?)
}

/// Bounded per-call schema traversal state with per-parameter budget isolation and
/// cycle-/depth-safe `TypeMask` memoization keyed by immutable schema node pointer.
pub(super) struct SchemaWork<'a> {
    root: Option<&'a Value>,
    budget: usize,
    call_budget: usize,
    exhausted: bool,
    masks: HashMap<*const Value, (u8, bool)>,
}

impl<'a> SchemaWork<'a> {
    pub(super) fn new(root: Option<&'a Value>) -> Self {
        Self::with_budget(root, MAX_SCHEMA_WORK)
    }

    pub(super) fn with_budget(root: Option<&'a Value>, budget: usize) -> Self {
        Self {
            root,
            budget,
            call_budget: MAX_CALL_SCHEMA_WORK.max(budget),
            exhausted: false,
            masks: HashMap::new(),
        }
    }

    pub(super) fn reset_budget(&mut self) {
        self.budget = MAX_SCHEMA_WORK.min(self.call_budget);
        self.exhausted = false;
    }

    pub(super) fn consume(&mut self) -> bool {
        if self.budget == 0 {
            self.exhausted = true;
            return false;
        }
        self.budget -= 1;
        self.call_budget = self.call_budget.saturating_sub(1);
        true
    }

    pub(super) fn is_exhausted(&self) -> bool {
        self.exhausted
    }

    pub(super) fn ref_target(&self, schema: &'a Value) -> Option<&'a Value> {
        ref_target(schema, self.root)
    }

    pub(super) fn schema_type_mask(&mut self, schema: &'a Value) -> u8 {
        self.schema_type_mask_with_invalid(schema).0
    }

    pub(super) fn optional_type_mask(&mut self, schema: Option<&'a Value>) -> u8 {
        if self.exhausted {
            TypeMask::ALL
        } else {
            schema.map_or(TypeMask::STR, |s| self.schema_type_mask(s))
        }
    }

    pub(super) fn schema_type_mask_with_invalid(&mut self, schema: &'a Value) -> (u8, bool) {
        if self.exhausted {
            return (TypeMask::ALL, false);
        }
        let mut active = Vec::new();
        let (mask, invalid, _) = self.schema_type_mask_inner(schema, 0, &mut active);
        if self.exhausted {
            (TypeMask::ALL, false)
        } else {
            (mask, invalid)
        }
    }

    fn schema_type_mask_inner(
        &mut self,
        schema: &'a Value,
        depth: usize,
        active: &mut Vec<*const Value>,
    ) -> (u8, bool, bool) {
        let Value::Object(obj) = schema else {
            if depth > 0 && !self.consume() {
                return (TypeMask::ALL, false, true);
            }
            return (
                if *schema == Value::Bool(false) {
                    0
                } else {
                    TypeMask::ALL
                },
                false,
                false,
            );
        };
        let ptr = schema as *const Value;
        if let Some(&(mask, invalid)) = self.masks.get(&ptr) {
            return (mask, invalid, false);
        }
        if depth >= MAX_SCHEMA_DEPTH || active.contains(&ptr) {
            return (TypeMask::ALL, false, true);
        }
        let direct_leaf = depth == 0
            && !obj.contains_key("$ref")
            && !COMBINERS.iter().any(|(k, _)| obj.contains_key(*k));
        if !direct_leaf && !self.consume() {
            return (TypeMask::ALL, false, true);
        }
        let mut tainted = false;
        let mut invalid = obj
            .get("type")
            .is_some_and(|t| !t.is_string() && !t.is_array());
        let mut mask = if invalid { 0 } else { TypeMask::local(obj) };
        if !direct_leaf {
            active.push(ptr);
            if let Some(target) = self.ref_target(schema) {
                let (target_mask, target_invalid, target_tainted) =
                    self.schema_type_mask_inner(target, depth + 1, active);
                if self.exhausted {
                    active.pop();
                    return (TypeMask::ALL, false, true);
                }
                mask &= target_mask;
                invalid |= target_invalid;
                tainted |= target_tainted;
            }
            for (key, all) in COMBINERS {
                let Some(branches) = obj
                    .get(key)
                    .and_then(Value::as_array)
                    .filter(|branches| all || !branches.is_empty())
                else {
                    continue;
                };
                let mut sub = if all { TypeMask::ALL } else { 0 };
                for branch in branches {
                    if !self.consume() {
                        active.pop();
                        return (TypeMask::ALL, false, true);
                    }
                    let (branch_mask, branch_invalid, branch_tainted) =
                        self.schema_type_mask_inner(branch, depth + 1, active);
                    if self.exhausted {
                        active.pop();
                        return (TypeMask::ALL, false, true);
                    }
                    invalid |= branch_invalid;
                    tainted |= branch_tainted;
                    if all {
                        sub &= branch_mask;
                        if sub == 0 {
                            break;
                        }
                    } else {
                        sub |= branch_mask;
                        if sub == TypeMask::ALL {
                            break;
                        }
                    }
                }
                mask &= sub;
            }
            active.pop();
        }
        mask = TypeMask::with_implicit(mask, obj);
        if obj.get("nullable").and_then(Value::as_bool) == Some(true) {
            mask |= TypeMask::NULL;
        }
        if !tainted {
            self.masks.insert(ptr, (mask, invalid));
        }
        (mask, invalid, tainted)
    }
}

fn walk_schema<'a, T>(
    schema: &'a Value,
    depth: usize,
    work: &mut SchemaWork<'a>,
    visit: &mut impl FnMut(&'a Value) -> std::ops::ControlFlow<T>,
) -> std::ops::ControlFlow<T> {
    if depth >= MAX_SCHEMA_DEPTH || (depth > 0 && !work.consume()) {
        return std::ops::ControlFlow::Continue(());
    }
    visit(schema)?;
    let target = work.ref_target(schema);
    let all_of = schema
        .get("allOf")
        .and_then(Value::as_array)
        .filter(|b| !b.is_empty());
    if (target.is_none() && all_of.is_none()) || (depth == 0 && !work.consume()) {
        return std::ops::ControlFlow::Continue(());
    }
    if let Some(target) = target {
        walk_schema(target, depth + 1, work, visit)?;
    }
    if let Some(branches) = all_of {
        for branch in branches {
            if work.is_exhausted() {
                return std::ops::ControlFlow::Continue(());
            }
            walk_schema(branch, depth + 1, work, visit)?;
        }
    }
    std::ops::ControlFlow::Continue(())
}

fn is_usable_subschema(schema: &Value) -> bool {
    schema.is_object() || schema.as_bool() == Some(true)
}

fn array_item_fallback(schema: &Value) -> Option<&Value> {
    match schema.get("items") {
        Some(Value::Array(_)) => schema.get("additionalItems"),
        items => items,
    }
    .filter(|v| is_usable_subschema(v))
}

pub(super) fn has_direct_fields(schema: &Value, bit: u8) -> bool {
    if bit == TypeMask::OBJ {
        schema
            .get("properties")
            .and_then(Value::as_object)
            .is_some_and(|p| !p.is_empty())
            || schema
                .get("additionalProperties")
                .is_some_and(is_usable_subschema)
    } else {
        schema
            .get("prefixItems")
            .and_then(Value::as_array)
            .is_some_and(|items| items.iter().any(is_usable_subschema))
            || schema
                .get("items")
                .and_then(Value::as_array)
                .is_some_and(|items| items.iter().any(is_usable_subschema))
            || array_item_fallback(schema).is_some()
    }
}

/// Resolves the subschema for object property `key` in a single pass, preferring declared
/// `properties` over `additionalProperties` across local `$ref` chains and `allOf` branches.
/// When sibling `$ref` or `allOf` branches define the same property key, the first matching
/// declaration wins.
pub(super) fn lookup_property<'a>(
    schema: &'a Value,
    key: &str,
    work: &mut SchemaWork<'a>,
) -> Option<&'a Value> {
    if work.is_exhausted() {
        return None;
    }
    let mut first_fallback = None;
    let primary = walk_schema(schema, 0, work, &mut |s| {
        if let Some(prop) = s
            .get("properties")
            .and_then(Value::as_object)
            .and_then(|p| p.get(key))
        {
            return std::ops::ControlFlow::Break(prop);
        }
        if first_fallback.is_none() {
            first_fallback = s
                .get("additionalProperties")
                .filter(|v| is_usable_subschema(v));
        }
        std::ops::ControlFlow::Continue(())
    })
    .break_value();
    if work.is_exhausted() {
        None
    } else {
        primary.or(first_fallback)
    }
}

/// Resolves the subschema for array element `index` in a single pass, preferring `prefixItems`
/// and Draft-07 tuple `items: [...]` over scalar `items` and `additionalItems` across local
/// `$ref` chains and `allOf` branches.
pub(super) fn lookup_array_item<'a>(
    schema: &'a Value,
    index: usize,
    work: &mut SchemaWork<'a>,
) -> Option<&'a Value> {
    if work.is_exhausted() {
        return None;
    }
    let mut first_fallback = None;
    let primary = walk_schema(schema, 0, work, &mut |s| {
        if let Some(item) = s
            .get("prefixItems")
            .and_then(Value::as_array)
            .and_then(|p| p.get(index))
            .or_else(|| s.get("items").and_then(Value::as_array)?.get(index))
            .filter(|v| is_usable_subschema(v))
        {
            return std::ops::ControlFlow::Break(item);
        }
        if first_fallback.is_none() {
            first_fallback = array_item_fallback(s);
        }
        std::ops::ControlFlow::Continue(())
    })
    .break_value();
    if work.is_exhausted() {
        None
    } else {
        primary.or(first_fallback)
    }
}

#[derive(Clone, Copy)]
pub(super) struct ArrayItemLayout<'a> {
    pub(super) tuple_len: usize,
    pub(super) fallback: Option<&'a Value>,
}

/// Summarizes an array container schema once so uniform arrays (and elements past any tuple
/// prefix) reuse the fallback item schema without per-element schema traversal.
pub(super) fn array_item_layout<'a>(
    schema: &'a Value,
    work: &mut SchemaWork<'a>,
) -> ArrayItemLayout<'a> {
    let mut layout = ArrayItemLayout {
        tuple_len: 0,
        fallback: None,
    };
    if work.is_exhausted() {
        return layout;
    }
    let _ = walk_schema(schema, 0, work, &mut |s| -> std::ops::ControlFlow<()> {
        if let Some(prefix) = s.get("prefixItems").and_then(Value::as_array) {
            layout.tuple_len = layout.tuple_len.max(prefix.len());
        }
        if let Some(tuple) = s.get("items").and_then(Value::as_array) {
            layout.tuple_len = layout.tuple_len.max(tuple.len());
        }
        if layout.fallback.is_none() {
            layout.fallback = array_item_fallback(s);
        }
        std::ops::ControlFlow::Continue(())
    });
    if work.is_exhausted() {
        ArrayItemLayout {
            tuple_len: 0,
            fallback: None,
        }
    } else {
        layout
    }
}

/// Unwraps a direct `$ref`, single-element `allOf`, or unique `anyOf`/`oneOf` branch matching
/// container type `bit` (`TypeMask::OBJ` or `TypeMask::ARR`) so container traversal resolves
/// indirection once per container rather than once per child.
pub(super) fn unwrap_unique_union<'a>(
    schema: &'a Value,
    bit: u8,
    work: &mut SchemaWork<'a>,
) -> &'a Value {
    unwrap_unique_union_inner(schema, bit, 0, work).unwrap_or(schema)
}

fn unwrap_unique_union_inner<'a>(
    schema: &'a Value,
    bit: u8,
    depth: usize,
    work: &mut SchemaWork<'a>,
) -> Option<&'a Value> {
    if depth >= MAX_SCHEMA_DEPTH || has_direct_fields(schema, bit) {
        return None;
    }
    let has_ref = schema.get("$ref").is_some();
    let all_of = schema
        .get("allOf")
        .and_then(Value::as_array)
        .filter(|b| !b.is_empty());
    let has_all_of = all_of.is_some();
    if !has_ref && !has_all_of && schema.get("anyOf").is_none() && schema.get("oneOf").is_none() {
        return None;
    }
    if !work.consume() {
        return None;
    }
    if !has_ref && !has_all_of {
        for key in ["anyOf", "oneOf"] {
            let Some(branches) = schema
                .get(key)
                .and_then(Value::as_array)
                .filter(|branches| !branches.is_empty())
            else {
                continue;
            };
            let mut matched = None;
            let mut ambiguous = false;
            for branch in branches {
                if !work.consume() {
                    return None;
                }
                let branch_mask = work.schema_type_mask(branch);
                if work.is_exhausted() {
                    return None;
                }
                if branch_mask & bit != 0 {
                    if matched.is_some() {
                        ambiguous = true;
                        break;
                    }
                    matched = Some(branch);
                }
            }
            if ambiguous {
                return None;
            }
            if let Some(branch) = matched {
                let unwrapped = unwrap_unique_union_inner(branch, bit, depth + 1, work);
                return if work.is_exhausted() {
                    None
                } else {
                    Some(unwrapped.unwrap_or(branch))
                };
            }
        }
    }
    if !has_all_of && let Some(target) = work.ref_target(schema) {
        let unwrapped = unwrap_unique_union_inner(target, bit, depth + 1, work);
        return if work.is_exhausted() {
            None
        } else {
            Some(unwrapped.unwrap_or(target))
        };
    }
    if !has_ref
        && let Some(branches) = all_of
        && branches.len() == 1
    {
        let unwrapped = unwrap_unique_union_inner(&branches[0], bit, depth + 1, work);
        return if work.is_exhausted() {
            None
        } else {
            Some(unwrapped.unwrap_or(&branches[0]))
        };
    }
    None
}

/// Preserve exact raw JSON tokens (such as >64-bit integers) on strict non-string scalars.
pub(super) fn strict_nonstring_raw<'a>(
    raw: &str,
    schema: Option<&'a Value>,
    work: &mut SchemaWork<'a>,
) -> Option<Box<serde_json::value::RawValue>> {
    let mask = work.schema_type_mask(schema?);
    if mask == 0 || mask & TypeMask::STR != 0 {
        return None;
    }
    serde_json::from_str::<Box<serde_json::value::RawValue>>(raw.trim()).ok()
}

/// Parse a declared JSON container before interpreting tag text inside it.
/// Raw strings and malformed non-strict values retain their dialect's fallback.
pub(super) fn container_parameter<'a, 's>(
    raw: &'a str,
    schema: Option<&'s Value>,
    work: &mut SchemaWork<'s>,
) -> std::result::Result<Option<(Box<serde_json::value::RawValue>, &'a str)>, InJsonString> {
    let trimmed = raw.trim_start();
    let first = trimmed.as_bytes().first().copied();
    let expected = match first {
        Some(b'[') => TypeMask::ARR,
        Some(b'{') => TypeMask::OBJ,
        _ => return Ok(None),
    };
    let Some(schema) = schema else {
        return Ok(None);
    };
    let mask = work.schema_type_mask(schema);
    if mask & expected == 0 || mask & TypeMask::STR != 0 {
        return Ok(None);
    }
    let mut stream =
        serde_json::Deserializer::from_str(trimmed).into_iter::<Box<serde_json::value::RawValue>>();
    match stream.next() {
        Some(Ok(value)) => Ok(Some((value, trimmed[stream.byte_offset()..].trim_start()))),
        Some(Err(e)) if e.is_eof() => {
            let (mut quoted, mut escaped) = (false, false);
            advance_json_string(trimmed.as_bytes(), &mut quoted, &mut escaped);
            if quoted { Err(InJsonString) } else { Ok(None) }
        }
        _ => Ok(None),
    }
}

pub(super) struct InJsonString;

pub(super) fn parameter_value<'a>(
    raw: &str,
    schema: Option<&'a Value>,
    work: &mut SchemaWork<'a>,
) -> Result<Value> {
    // Tool schemas guide tag-to-JSON conversion; non-strict calls retain invalid values.
    if work.is_exhausted() {
        return Ok(serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.into())));
    }
    let Some(schema) = schema else {
        return Ok(Value::String(raw.into()));
    };
    let (mask, invalid) = work.schema_type_mask_with_invalid(schema);
    if mask == TypeMask::ALL {
        return Ok(serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.into())));
    }
    if mask == TypeMask::STR {
        return Ok(Value::String(raw.into()));
    }
    let parsed = serde_json::from_str::<Value>(raw).ok();
    if let Some(value) = &parsed
        && !value.is_string()
        && mask & TypeMask::from_value(value) != 0
    {
        return Ok(value.clone());
    }
    if mask & TypeMask::STR != 0 {
        return Ok(Value::String(raw.into()));
    }
    if invalid {
        return Err("invalid tool parameter type declaration".into());
    }
    Ok(parsed.unwrap_or_else(|| Value::String(raw.into())))
}

#[cfg(kani)]
mod kani_proofs;

#[cfg(test)]
mod tests {
    use super::*;

    struct MultiCallDialect;
    impl ToolDialect for MultiCallDialect {
        const NAME: &'static str = "multi";
        const TRIM_NEWLINES: bool = false;
        const OPEN: &'static str = "<T>";
        const CLOSE: &'static str = "</T>";
        fn parse(body: &str, _tools: &[Value]) -> Result<Vec<(String, String)>> {
            Ok(body
                .split(',')
                .map(|name| (name.to_owned(), "{}".to_owned()))
                .collect())
        }
        fn parse_eos(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
            Self::parse(body, tools)
        }
        fn starts_call(text: &str) -> Option<bool> {
            let rest = text.strip_prefix(Self::OPEN).unwrap_or(text);
            if rest.is_empty() || rest == "maybe" {
                None
            } else {
                Some(true)
            }
        }
    }

    #[test]
    fn emit_calls_and_finish_track_call_indices_and_reject_unconfirmed_or_json_string() {
        let mut parser = TaggedOutput::<MultiCallDialect>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: vec![serde_json::json!({"function": {"name": "a"}})],
        });
        let first = parser.push(Input::Text("<T>a</T><T>b,c")).unwrap();
        assert_eq!(parser.calls, 1);
        assert!(matches!(first[0], Event::ToolBegin { index: 0, .. }));
        let rest = parser.finish(Termination::Eos).unwrap();
        assert_eq!(parser.calls, 3);
        let indices: Vec<_> = rest
            .iter()
            .filter_map(|e| match e {
                Event::ToolBegin { index, .. } => Some(*index),
                _ => None,
            })
            .collect();
        assert_eq!(indices, vec![1, 2]);

        // Unconfirmed opener promoted at finish is rejected even if parse_eos would succeed.
        let mut undecided = TaggedOutput::<MultiCallDialect>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: vec![serde_json::json!({"function": {"name": "maybe"}})],
        });
        assert!(undecided.push(Input::Text("<T>maybe")).unwrap().is_empty());
        assert!(undecided.finish(Termination::Eos).is_err());

        // Unfinished JSON string inside TaggedTools is rejected at EOS even if confirmed.
        let mut tools = TaggedTools::<MultiCallDialect> {
            dialect: std::marker::PhantomData,
            buffer: "a".into(),
            close: MultiCallDialect::CLOSE.into(),
            search_from: 0,
            in_json_string: true,
            in_value: false,
            escaped: false,
            confirmed: true,
            outer_closed: false,
            tools: Arc::from([]),
            index: 0,
        };
        assert!(tools.finish(Termination::Eos).is_err());
    }

    #[test]
    fn tagged_tools_advances_search_cursor_across_multi_kilobyte_streams() {
        use crate::output::chatml::FunctionTags;
        use serde_json::json;

        let tools: Arc<[Value]> = vec![json!({
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"}
                    }
                }
            }
        })]
        .into();
        let segment = "line with café 世界 😀 and partial < or </ or </func or </tool_cal text\n";
        let body_content = segment.repeat(950);
        assert!(body_content.len() > 64 * 1024);
        let prefix = format!(
            "<function=write_file>\n<parameter=path>\nsrc/lib.rs\n</parameter>\n<parameter=content>\n{body_content}"
        );
        let suffix = "\n</parameter>\n</function>\n</tool_call>Done.";
        let full = format!("{prefix}{suffix}");

        let mut single = TaggedTools::<FunctionTags<true>> {
            dialect: std::marker::PhantomData,
            buffer: String::new(),
            close: FunctionTags::<true>::CLOSE.into(),
            search_from: 0,
            in_json_string: false,
            in_value: false,
            escaped: false,
            confirmed: true,
            outer_closed: false,
            tools: tools.clone(),
            index: 0,
        };
        let expected = single.push(Input::Text(&full)).unwrap();
        assert_eq!(expected.remainder.as_deref(), Some("\n</tool_call>Done."));

        let mut streamed = TaggedTools::<FunctionTags<true>> {
            dialect: std::marker::PhantomData,
            buffer: String::new(),
            close: FunctionTags::<true>::CLOSE.into(),
            search_from: 0,
            in_json_string: false,
            in_value: false,
            escaped: false,
            confirmed: true,
            outer_closed: false,
            tools,
            index: 0,
        };
        let max_close = "</tool_call>".len().max("</function>".len());
        let mut last_search_from = 0;
        let chars: Vec<char> = prefix.chars().collect();
        for chunk in chars.chunks(3) {
            let text: String = chunk.iter().collect();
            let progress = streamed.push(Input::Text(&text)).unwrap();
            assert!(progress.events.is_empty());
            assert!(progress.remainder.is_none());
            assert!(streamed.search_from >= last_search_from);
            if streamed.buffer.len() >= max_close {
                // At most max_close - 1 trailing bytes plus up to 3 UTF-8 continuation bytes stay unscanned.
                assert!(
                    streamed.buffer.len() - streamed.search_from <= max_close + 3,
                    "buffer_len={} search_from={}",
                    streamed.buffer.len(),
                    streamed.search_from
                );
            }
            last_search_from = streamed.search_from;
        }
        let mut actual_events = Vec::new();
        let mut actual_remainder = None;
        let mut suffix_chars = suffix.chars();
        for ch in suffix_chars.by_ref() {
            let text = ch.to_string();
            let progress = streamed.push(Input::Text(&text)).unwrap();
            actual_events.extend(progress.events);
            if let Some(mut remainder) = progress.remainder {
                remainder.extend(suffix_chars);
                actual_remainder = Some(remainder);
                break;
            }
        }
        assert_eq!(actual_events, expected.events);
        assert_eq!(actual_remainder, expected.remainder);
    }

    #[test]
    fn tagged_tools_recovers_from_closing_tags_inside_json_strings() {
        use crate::output::chatml::ChatMlOutput;
        use serde_json::json;

        fn coalesce_content(events: Vec<Event>) -> Vec<Event> {
            let mut merged: Vec<Event> = Vec::new();
            for event in events {
                match (merged.last_mut(), event) {
                    (Some(Event::Content(prev)), Event::Content(next)) => prev.push_str(&next),
                    (_, other) => merged.push(other),
                }
            }
            merged
        }

        let config = OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: vec![json!({
                "type": "function",
                "function": {
                    "name": "patch",
                    "strict": true,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "ops": {"type": "array", "items": {"type": "string"}},
                            "meta": {"type": "object"}
                        },
                        "required": ["ops", "meta"],
                        "additionalProperties": false
                    }
                }
            })],
        };
        let payload = concat!(
            "Applying edit.\n\n<tool_call>\n<function=patch>\n",
            "<parameter=ops>\n",
            r#"["keep </function>", "escaped \"</tool_call>\" and \\", "end with </function>", "tail </tool_call>"]"#,
            "\n</parameter>\n",
            "<parameter=meta>\n",
            r#"{"note": "café </function> 世界 </tool_call>", "closing": "</function>"}"#,
            "\n</parameter>\n</function>\n</tool_call>After.",
        );

        let mut whole = ChatMlOutput::new(config.clone());
        let mut expected = whole.push(Input::Text(payload)).unwrap();
        expected.extend(whole.finish(Termination::Eos).unwrap());
        let expected = coalesce_content(expected);

        for step in [1usize, 2, 5, 11, 12, 13] {
            let mut parser = ChatMlOutput::new(config.clone());
            let mut actual = Vec::new();
            let chars: Vec<char> = payload.chars().collect();
            for chunk in chars.chunks(step) {
                let text: String = chunk.iter().collect();
                actual.extend(parser.push(Input::Text(&text)).unwrap());
            }
            actual.extend(parser.finish(Termination::Eos).unwrap());
            assert_eq!(coalesce_content(actual), expected, "chunk step {step}");
        }
    }

    #[test]
    fn tagged_json_advances_cursor_preserves_json_string_state_and_eos() {
        use crate::output::tagged_json::TaggedJson;
        use serde_json::json;

        let make_tools = |tools: Arc<[Value]>| TaggedTools::<TaggedJson> {
            dialect: std::marker::PhantomData,
            buffer: String::new(),
            close: "</tool_call>".into(),
            search_from: 0,
            in_json_string: false,
            in_value: false,
            escaped: false,
            confirmed: true,
            outer_closed: false,
            tools,
            index: 0,
        };
        let tools: Arc<[Value]> = vec![json!({
            "type": "function",
            "function": {"name": "write_file"}
        })]
        .into();

        // 1. JSON string containing escaped quotes, escaped backslashes, and literal closing tags
        //    must produce identical events across every chunk boundary size.
        let payload = concat!(
            r#"{"name":"write_file","arguments":{"note":"café \"</tool_call>\" \\"#,
            r#" and </tool_call> tail","count":12345678901234567890}}</tool_call>After."#,
        );
        let mut whole = make_tools(tools.clone());
        let expected = whole.push(Input::Text(payload)).unwrap();
        assert_eq!(expected.remainder.as_deref(), Some("After."));

        for step in [1usize, 2, 3, 7, 11, 12, 13, 19] {
            let mut streamed = make_tools(tools.clone());
            let mut events = Vec::new();
            let mut remainder = None;
            let chars: Vec<char> = payload.chars().collect();
            let mut iter = chars.chunks(step);
            for chunk in iter.by_ref() {
                let text: String = chunk.iter().collect();
                let progress = streamed.push(Input::Text(&text)).unwrap();
                events.extend(progress.events);
                if let Some(mut rem) = progress.remainder {
                    for tail_chunk in iter {
                        rem.extend(tail_chunk);
                    }
                    remainder = Some(rem);
                    break;
                }
            }
            assert_eq!(events, expected.events, "chunk step {step}");
            assert_eq!(remainder, expected.remainder, "chunk step {step}");
        }

        // 2. Long non-string JSON body (large integer array) advances search_from linearly on misses.
        let mut long_parser = make_tools(tools.clone());
        let prefix = format!(r#"{{"name":"write_file","arguments":{{"nums":[{}"#, "12345,".repeat(12_000));
        let mut prev_cursor = 0;
        let max_close = "</tool_call>".len();
        for chunk in prefix.as_bytes().chunks(17) {
            let text = std::str::from_utf8(chunk).unwrap();
            let progress = long_parser.push(Input::Text(text)).unwrap();
            assert!(progress.events.is_empty());
            assert!(long_parser.search_from >= prev_cursor);
            if long_parser.buffer.len() >= max_close {
                assert!(long_parser.buffer.len() - long_parser.search_from <= max_close + 3);
            }
            prev_cursor = long_parser.search_from;
        }
        let done = long_parser.push(Input::Text("0]}}</tool_call>")).unwrap();
        assert_eq!(done.events.len(), 3);
        assert_eq!(done.remainder.as_deref(), Some(""));

        // 3. Unclosed-tag EOS call whose closing quote sits inside the trailing `max_close - 1`
        //    bytes must not leave `in_json_string` latched true at finish(Eos).
        let eos_body = r#"{"name":"write_file","arguments":{"x":"abcdefgh"}}"#;
        let mut eos_single = make_tools(tools.clone());
        assert!(eos_single.push(Input::Text(eos_body)).unwrap().events.is_empty());
        assert!(!eos_single.in_json_string);
        let eos_events = eos_single.finish(Termination::Eos).unwrap();
        assert_eq!(eos_events.len(), 3);

        // Also test when an escape sequence straddles `len - (max_close - 1)` right before EOS.
        let eos_escaped = r#"{"name":"write_file","arguments":{"x":"abc\"def"}}"#;
        for split in 1..eos_escaped.len() {
            let mut p = make_tools(tools.clone());
            assert!(p.push(Input::Text(&eos_escaped[..split])).unwrap().events.is_empty());
            assert!(p.push(Input::Text(&eos_escaped[split..])).unwrap().events.is_empty());
            assert!(!p.in_json_string, "split={split}");
            assert_eq!(p.finish(Termination::Eos).unwrap().len(), 3, "split={split}");
        }
    }

    #[test]
    fn resolve_local_ref_and_schema_type_mask_enforce_rfc6901_and_work_bounds() {
        use serde_json::json;

        let root = json!({
            "": {"type": "boolean"},
            "description": "not a schema",
            "type": "object",
            "properties": {
                "x": {"anyOf": [{"type": "integer"}, {"type": "string"}]}
            },
            "$defs": {
                "a": {"b": {"type": "number"}},
                "a/b": {"type": "string"},
                "c~d": {"type": "integer"},
                "a~1b": {"type": "boolean"},
                "a/0b": {"type": "null"},
                "my type": {"type": "string"},
                "Page[Item]": {"type": "object"},
                "100%": {"type": "integer"},
                "café": {"type": "string"},
                "Allow": true,
                "Deny": false
            }
        });
        assert_eq!(resolve_local_ref(&root, "#"), Some(&root));
        assert_eq!(
            resolve_local_ref(&root, "#/"),
            Some(&json!({"type": "boolean"}))
        );
        assert_eq!(
            resolve_local_ref(&root, "#/$defs/a~1b"),
            Some(&json!({"type": "string"}))
        );
        assert_eq!(
            resolve_local_ref(&root, "#/$defs/c~0d"),
            Some(&json!({"type": "integer"}))
        );
        assert_eq!(
            resolve_local_ref(&root, "#/$defs/a~01b"),
            Some(&json!({"type": "boolean"}))
        );
        assert_eq!(
            resolve_local_ref(&root, "#/$defs/a~10b"),
            Some(&json!({"type": "null"}))
        );
        assert_eq!(
            resolve_local_ref(&root, "#/$defs/my%20type"),
            Some(&json!({"type": "string"}))
        );
        assert_eq!(
            resolve_local_ref(&root, "#/$defs/Page%5BItem%5D"),
            Some(&json!({"type": "object"}))
        );
        assert_eq!(
            resolve_local_ref(&root, "#/$defs/100%25"),
            Some(&json!({"type": "integer"}))
        );
        assert_eq!(
            resolve_local_ref(&root, "#/$defs/caf%C3%A9"),
            Some(&json!({"type": "string"}))
        );
        assert_eq!(
            resolve_local_ref(&root, "#/$defs/a%2Fb"),
            Some(&json!({"type": "number"}))
        );
        assert_eq!(
            resolve_local_ref(&root, "#/$defs/a%7E1b"),
            Some(&json!({"type": "string"}))
        );
        assert_eq!(
            resolve_local_ref(&root, "#/properties/x/anyOf/0"),
            Some(&json!({"type": "integer"}))
        );
        assert_eq!(
            resolve_local_ref(&root, "#/$defs/Allow"),
            Some(&json!(true))
        );
        assert_eq!(
            resolve_local_ref(&root, "#/$defs/Deny"),
            Some(&json!(false))
        );

        for invalid in [
            "https://example.com/schema.json#/$defs/a~1b",
            "#anchor",
            "#/$defs/a~2b",
            "#/$defs/trailing~",
            "#/$defs/~~0",
            "#/$defs/bad%ZZ",
            "#/$defs/short%2",
            "#/$defs/bad%FF",
            "#/properties/x/anyOf/01",
            "#/properties/x/anyOf/-",
            "#/description",
            "#/$defs/Missing",
        ] {
            assert_eq!(resolve_local_ref(&root, invalid), None, "{invalid}");
        }

        // Draft-07 tuple `items: [...]` + `additionalItems` resolves across `$ref`.
        let tuple_root = json!({
            "$defs": {
                "Tuple": {
                    "type": "array",
                    "items": [{"type": "string"}, {"type": "integer"}],
                    "additionalItems": {"type": "boolean"}
                }
            },
            "$ref": "#/$defs/Tuple"
        });
        let mut work = SchemaWork::new(Some(&tuple_root));
        assert_eq!(
            lookup_array_item(&tuple_root, 0, &mut work),
            Some(&json!({"type": "string"}))
        );
        assert_eq!(
            lookup_array_item(&tuple_root, 1, &mut work),
            Some(&json!({"type": "integer"}))
        );
        assert_eq!(
            lookup_array_item(&tuple_root, 2, &mut work),
            Some(&json!({"type": "boolean"}))
        );

        // Single-pass lookup_property and lookup_array_item preserve primary-over-fallback
        // precedence even when an earlier allOf branch defines a fallback.
        let precedence = json!({
            "obj": {
                "allOf": [
                    {"additionalProperties": {"type": "string"}},
                    {"properties": {"x": {"type": "integer"}}}
                ]
            },
            "arr": {
                "allOf": [
                    {"items": {"type": "string"}},
                    {"prefixItems": [{"type": "integer"}]}
                ]
            }
        });
        let mut prec_work = SchemaWork::new(Some(&precedence));
        assert_eq!(
            lookup_property(&precedence["obj"], "x", &mut prec_work),
            Some(&json!({"type": "integer"}))
        );
        assert_eq!(
            lookup_property(&precedence["obj"], "other", &mut prec_work),
            Some(&json!({"type": "string"}))
        );
        assert_eq!(
            lookup_array_item(&precedence["arr"], 0, &mut prec_work),
            Some(&json!({"type": "integer"}))
        );
        assert_eq!(
            lookup_array_item(&precedence["arr"], 1, &mut prec_work),
            Some(&json!({"type": "string"}))
        );

        // unwrap_unique_union resolves direct $ref, single-element allOf, and empty/false-field
        // wrapper unions once while stopping on usable direct fields or composite constraints.
        let unwrap_root = json!({
            "$defs": {
                "Obj": {"type": "object", "properties": {"a": {"type": "integer"}}},
                "Arr": {"type": "array", "items": {"type": "integer"}}
            },
            "direct_ref": {"$ref": "#/$defs/Obj"},
            "single_allof": {"allOf": [{"$ref": "#/$defs/Arr"}]},
            "empty_allof_union": {"allOf": [], "anyOf": [{"$ref": "#/$defs/Obj"}, {"type": "null"}]},
            "empty_props_union": {
                "type": "object",
                "properties": {},
                "anyOf": [{"$ref": "#/$defs/Obj"}, {"type": "null"}]
            },
            "false_addl_union": {
                "type": "object",
                "additionalProperties": false,
                "anyOf": [{"$ref": "#/$defs/Obj"}, {"type": "null"}]
            },
            "false_items_union": {
                "items": false,
                "anyOf": [{"$ref": "#/$defs/Arr"}, {"type": "null"}]
            },
            "empty_items_union": {
                "items": [],
                "anyOf": [{"$ref": "#/$defs/Arr"}, {"type": "null"}]
            },
            "empty_prefix_union": {
                "prefixItems": [],
                "anyOf": [{"$ref": "#/$defs/Arr"}, {"type": "null"}]
            },
            "direct_addl_schema": {
                "type": "object",
                "additionalProperties": {"type": "integer"},
                "anyOf": [{"$ref": "#/$defs/Obj"}, {"type": "null"}]
            },
            "direct_addl_items": {
                "items": [],
                "additionalItems": {"type": "integer"},
                "anyOf": [{"$ref": "#/$defs/Arr"}, {"type": "null"}]
            },
            "composite": {"$ref": "#/$defs/Obj", "allOf": [{"properties": {"b": {"type": "string"}}}]}
        });
        let mut unwrap_work = SchemaWork::new(Some(&unwrap_root));
        assert!(std::ptr::eq(
            unwrap_unique_union(&unwrap_root["direct_ref"], TypeMask::OBJ, &mut unwrap_work),
            &unwrap_root["$defs"]["Obj"]
        ));
        assert!(std::ptr::eq(
            unwrap_unique_union(
                &unwrap_root["single_allof"],
                TypeMask::ARR,
                &mut unwrap_work
            ),
            &unwrap_root["$defs"]["Arr"]
        ));
        assert!(std::ptr::eq(
            unwrap_unique_union(
                &unwrap_root["empty_allof_union"],
                TypeMask::OBJ,
                &mut unwrap_work
            ),
            &unwrap_root["$defs"]["Obj"]
        ));
        assert!(std::ptr::eq(
            unwrap_unique_union(
                &unwrap_root["empty_props_union"],
                TypeMask::OBJ,
                &mut unwrap_work
            ),
            &unwrap_root["$defs"]["Obj"]
        ));
        assert!(std::ptr::eq(
            unwrap_unique_union(
                &unwrap_root["false_addl_union"],
                TypeMask::OBJ,
                &mut unwrap_work
            ),
            &unwrap_root["$defs"]["Obj"]
        ));
        assert!(std::ptr::eq(
            unwrap_unique_union(
                &unwrap_root["false_items_union"],
                TypeMask::ARR,
                &mut unwrap_work
            ),
            &unwrap_root["$defs"]["Arr"]
        ));
        assert!(std::ptr::eq(
            unwrap_unique_union(
                &unwrap_root["empty_items_union"],
                TypeMask::ARR,
                &mut unwrap_work
            ),
            &unwrap_root["$defs"]["Arr"]
        ));
        assert!(std::ptr::eq(
            unwrap_unique_union(
                &unwrap_root["empty_prefix_union"],
                TypeMask::ARR,
                &mut unwrap_work
            ),
            &unwrap_root["$defs"]["Arr"]
        ));
        assert!(std::ptr::eq(
            unwrap_unique_union(
                &unwrap_root["direct_addl_schema"],
                TypeMask::OBJ,
                &mut unwrap_work
            ),
            &unwrap_root["direct_addl_schema"]
        ));
        assert!(std::ptr::eq(
            unwrap_unique_union(
                &unwrap_root["direct_addl_items"],
                TypeMask::ARR,
                &mut unwrap_work
            ),
            &unwrap_root["direct_addl_items"]
        ));
        assert!(std::ptr::eq(
            unwrap_unique_union(&unwrap_root["composite"], TypeMask::OBJ, &mut unwrap_work),
            &unwrap_root["composite"]
        ));

        // Exact-budget completion keeps a valid leaf mask instead of discarding it at budget == 0.
        let exact_root = json!({
            "$defs": {"Zip": {"type": "string"}},
            "properties": {"zip": {"$ref": "#/$defs/Zip"}}
        });
        let mut exact_ok = SchemaWork::with_budget(Some(&exact_root), 2);
        assert_eq!(
            exact_ok.schema_type_mask(&exact_root["properties"]["zip"]),
            TypeMask::STR
        );
        assert!(!exact_ok.is_exhausted());
        let mut exact_short = SchemaWork::with_budget(Some(&exact_root), 1);
        assert_eq!(
            exact_short.schema_type_mask(&exact_root["properties"]["zip"]),
            TypeMask::ALL
        );
        assert!(exact_short.is_exhausted());

        // Direct depth-0 leaf schemas (no `$ref` or combiners) resolve without consuming budget,
        // so direct leaves remain typed even when a call's shared schema budget reaches 0.
        let mut zero_budget = SchemaWork::with_budget(Some(&exact_root), 0);
        assert_eq!(
            zero_budget.schema_type_mask(&exact_root["$defs"]["Zip"]),
            TypeMask::STR
        );
        assert_eq!(zero_budget.schema_type_mask(&json!(false)), 0);
        assert!(!zero_budget.is_exhausted());
        assert_eq!(
            zero_budget.schema_type_mask(&exact_root["properties"]["zip"]),
            TypeMask::ALL
        );
        assert!(zero_budget.is_exhausted());

        // Cycle-safe and depth-safe memoization never poisons later lookups on the same SchemaWork.
        let cycle_root = json!({
            "$defs": {
                "A": {"type": "string", "$ref": "#/$defs/B"},
                "B": {"$ref": "#/$defs/A"}
            }
        });
        let mut cycle_work = SchemaWork::new(Some(&cycle_root));
        assert_eq!(
            cycle_work.schema_type_mask(&cycle_root["$defs"]["A"]),
            TypeMask::STR
        );
        assert_eq!(
            cycle_work.schema_type_mask(&cycle_root["$defs"]["B"]),
            TypeMask::STR
        );

        let mut deep_defs = Map::new();
        deep_defs.insert("D130".into(), json!({"type": "string"}));
        for i in (0..130).rev() {
            deep_defs.insert(
                format!("D{i}"),
                json!({"$ref": format!("#/$defs/D{}", i + 1)}),
            );
        }
        let deep_root = json!({"$defs": deep_defs});
        let mut deep_work = SchemaWork::new(Some(&deep_root));
        assert_eq!(
            deep_work.schema_type_mask(&deep_root["$defs"]["D0"]),
            TypeMask::ALL
        );
        assert_eq!(
            deep_work.schema_type_mask(&deep_root["$defs"]["D100"]),
            TypeMask::STR
        );

        // Memoized 32-level diamond `$ref` DAG resolves accurately in O(nodes) work, while a
        // schema exceeding MAX_SCHEMA_WORK distinct branches still fails open via exhaustion.
        let mut defs = Map::new();
        defs.insert("L32".into(), json!({"type": "string"}));
        for i in (0..32).rev() {
            let next = format!("#/$defs/L{}", i + 1);
            defs.insert(
                format!("L{i}"),
                json!({"anyOf": [{"$ref": next}, {"$ref": next}]}),
            );
        }
        let dag =
            json!({"$defs": defs, "type": "object", "properties": {"x": {"$ref": "#/$defs/L0"}}});
        let mut dag_work = SchemaWork::new(Some(&dag));
        assert_eq!(
            dag_work.schema_type_mask(&dag["properties"]["x"]),
            TypeMask::STR
        );
        assert!(!dag_work.is_exhausted());

        let huge_branches: Vec<Value> = (0..(MAX_SCHEMA_WORK + 64))
            .map(|_| json!({"type": "string"}))
            .collect();
        let huge = json!({"anyOf": huge_branches});
        let mut huge_work = SchemaWork::new(Some(&huge));
        assert_eq!(huge_work.schema_type_mask(&huge), TypeMask::ALL);
        assert!(huge_work.is_exhausted());
    }
}
