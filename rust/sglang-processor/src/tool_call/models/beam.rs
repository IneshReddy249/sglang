use std::collections::{HashMap, HashSet};

use serde_json::Value;

use crate::beam_format::{
    BeamPrefixState, CONTENT_OPEN, THINK_CLOSES, THINK_OPEN, TOOL_CLOSES, beam_json_param_keys,
    beam_prefix_region_state_with_keys, closer_prefix_at_eof, coerce_xml_value,
    find_beam_tool_closer, find_earliest_literal, find_tool_opener, longest_literal_prefix_hold,
    parse_xml_parameters_with_json_keys, partial_tool_opener_len, resolve_property_schema,
    schema_types,
};
use crate::py::python_dict;
use crate::tool_call::{Parsed, ToolCallItem, ToolDetector};

#[derive(Debug, Clone)]
enum ToolState {
    Outside,
    InThinking,
    InCall {
        name: String,
        body: String,
        name_streamed: bool,
    },
}

#[derive(Debug, Clone)]
pub(crate) struct BeamToolDetector {
    known_tools: HashMap<String, Option<Value>>,
    constrained: bool,
    json_keys: HashMap<String, HashSet<String>>,
    forward_unknown: bool,
    prefix_state: BeamPrefixState,
    state: ToolState,
    buf: String,
    ended_at_answer: bool,
    current_tool_id: i64,
    incomplete_calls: HashSet<i64>,
}

impl BeamToolDetector {
    pub(crate) fn new_with_prefix(tools: &[Value], constrained: bool, prefix: &str) -> Self {
        let mut known_tools = HashMap::with_capacity(tools.len());
        for tool in tools {
            if let Some(name) = tool["function"]["name"].as_str() {
                let params = tool["function"]
                    .get("parameters")
                    .filter(|v| !v.is_null())
                    .cloned();
                known_tools.insert(name.to_owned(), params);
            }
        }
        let json_keys = if constrained {
            beam_json_param_keys(tools)
        } else {
            HashMap::new()
        };
        let forward_unknown = std::env::var("SGLANG_FORWARD_UNKNOWN_TOOLS")
            .ok()
            .is_some_and(|v| {
                matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes")
            });
        let prefix_state = if !prefix.is_empty() {
            beam_prefix_region_state_with_keys(prefix, &json_keys, constrained)
        } else {
            BeamPrefixState::Outside
        };
        let (state, ended_at_answer) = match &prefix_state {
            BeamPrefixState::InContent if constrained => (ToolState::Outside, true),
            BeamPrefixState::InThinking if constrained => (ToolState::InThinking, false),
            BeamPrefixState::InToolCall { tool_name, body } => (
                ToolState::InCall {
                    name: tool_name.clone(),
                    body: body.clone(),
                    name_streamed: false,
                },
                false,
            ),
            _ => (ToolState::Outside, false),
        };
        Self {
            known_tools,
            constrained,
            json_keys,
            forward_unknown,
            prefix_state,
            state,
            buf: String::new(),
            ended_at_answer,
            current_tool_id: 0,
            incomplete_calls: HashSet::new(),
        }
    }

    fn accepts_tool(&self, name: &str) -> bool {
        self.known_tools.contains_key(name) || self.forward_unknown
    }

    fn parse_arguments(&self, name: &str, body: &str) -> String {
        let json_keys = self.constrained.then(|| self.json_keys.get(name)).flatten();
        let raw_pairs = parse_xml_parameters_with_json_keys(body, json_keys);
        let root_schema = self.known_tools.get(name).and_then(Option::as_ref);
        let props = root_schema
            .and_then(|s| s.get("properties"))
            .and_then(Value::as_object);
        let pairs = raw_pairs.into_iter().map(|(key, raw)| {
            let dumped = match (props.and_then(|p| p.get(&key)), root_schema) {
                (Some(prop_schema), Some(root)) => {
                    let resolved = resolve_property_schema(prop_schema, root);
                    let types = schema_types(&resolved);
                    coerce_xml_value(&raw, &types)
                }
                _ => coerce_xml_value(&raw, &[]),
            };
            (key, dumped)
        });
        python_dict(pairs)
    }

    fn feed(
        &mut self,
        chunk: &str,
        stream_names: bool,
        normal: &mut String,
        calls: &mut Vec<ToolCallItem>,
    ) {
        if chunk.is_empty() {
            return;
        }
        if self.ended_at_answer {
            normal.push_str(chunk);
            return;
        }
        match &mut self.state {
            ToolState::Outside | ToolState::InThinking => self.buf.push_str(chunk),
            ToolState::InCall { body, .. } => body.push_str(chunk),
        }
        loop {
            match &mut self.state {
                ToolState::Outside => {
                    let think_pos = self
                        .constrained
                        .then(|| self.buf.find(THINK_OPEN))
                        .flatten();
                    let answer_pos = self
                        .constrained
                        .then(|| self.buf.find(CONTENT_OPEN))
                        .flatten();
                    let tool_match = find_tool_opener(&self.buf);
                    let earliest = [
                        think_pos.map(|p| (p, 0u8)),
                        answer_pos.map(|p| (p, 1u8)),
                        tool_match.map(|(p, _, _)| (p, 2u8)),
                    ]
                    .into_iter()
                    .flatten()
                    .min_by_key(|&(p, k)| (p, k));
                    match earliest {
                        Some((pos, 0)) => {
                            let end = pos + THINK_OPEN.len();
                            normal.push_str(&self.buf[..end]);
                            self.buf.drain(..end);
                            self.state = ToolState::InThinking;
                        }
                        Some((_, 1)) => {
                            self.ended_at_answer = true;
                            normal.push_str(&self.buf);
                            self.buf.clear();
                            break;
                        }
                        Some((start, 2)) => {
                            let (_, name, end) = tool_match.expect("matched tool opener");
                            if stream_names && end == self.buf.len() {
                                normal.push_str(&self.buf[..start]);
                                self.buf.drain(..start);
                                break;
                            }
                            normal.push_str(&self.buf[..start]);
                            let name = name.to_owned();
                            let rest = self.buf.split_off(end);
                            self.buf.clear();
                            let name_streamed = if stream_names && self.accepts_tool(&name) {
                                let idx = self.current_tool_id;
                                calls.push(ToolCallItem {
                                    tool_index: idx,
                                    name: name.clone(),
                                    parameters: String::new(),
                                });
                                self.incomplete_calls.insert(idx);
                                true
                            } else {
                                false
                            };
                            self.state = ToolState::InCall {
                                name,
                                body: rest,
                                name_streamed,
                            };
                        }
                        _ => {
                            let mut keep = partial_tool_opener_len(&self.buf);
                            if self.constrained {
                                keep = keep.max(longest_literal_prefix_hold(
                                    &self.buf,
                                    &[CONTENT_OPEN, THINK_OPEN],
                                ));
                            }
                            let emit_len = self.buf.len() - keep;
                            if emit_len > 0 {
                                normal.push_str(&self.buf[..emit_len]);
                                self.buf.drain(..emit_len);
                            }
                            break;
                        }
                    }
                }
                ToolState::InThinking => {
                    if let Some((pos, len)) = find_earliest_literal(&self.buf, THINK_CLOSES) {
                        let end = pos + len;
                        normal.push_str(&self.buf[..end]);
                        self.buf.drain(..end);
                        self.state = ToolState::Outside;
                    } else {
                        let keep = longest_literal_prefix_hold(&self.buf, THINK_CLOSES);
                        let emit_len = self.buf.len() - keep;
                        if emit_len > 0 {
                            normal.push_str(&self.buf[..emit_len]);
                            self.buf.drain(..emit_len);
                        }
                        break;
                    }
                }
                ToolState::InCall {
                    name,
                    body,
                    name_streamed,
                } => {
                    if stream_names
                        && !*name_streamed
                        && (self.known_tools.contains_key(name.as_str()) || self.forward_unknown)
                    {
                        let idx = self.current_tool_id;
                        calls.push(ToolCallItem {
                            tool_index: idx,
                            name: name.clone(),
                            parameters: String::new(),
                        });
                        self.incomplete_calls.insert(idx);
                        *name_streamed = true;
                    }
                    let json_keys = self
                        .constrained
                        .then(|| self.json_keys.get(name.as_str()))
                        .flatten();
                    if let Some((close_pos, close_len)) =
                        find_beam_tool_closer(body, self.constrained, json_keys)
                    {
                        let call_name = std::mem::take(name);
                        let streamed = *name_streamed;
                        let call_body = body[..close_pos].to_owned();
                        let rest = body[close_pos + close_len..].to_owned();
                        self.state = ToolState::Outside;
                        self.buf = rest;
                        self.emit_closed_call(&call_name, &call_body, streamed, calls);
                    } else {
                        break;
                    }
                }
            }
        }
    }

    fn finalize(&mut self, normal: &mut String, calls: &mut Vec<ToolCallItem>) {
        let state = std::mem::replace(&mut self.state, ToolState::Outside);
        match state {
            ToolState::Outside => {
                let tail = std::mem::take(&mut self.buf);
                if let Some((start, _, _)) = find_tool_opener(&tail) {
                    normal.push_str(&tail[..start]);
                } else {
                    normal.push_str(&tail);
                }
            }
            ToolState::InThinking => {
                normal.push_str(&std::mem::take(&mut self.buf));
            }
            ToolState::InCall {
                name,
                body,
                name_streamed,
            } => {
                if let Some(cut) = closer_prefix_at_eof(&body, TOOL_CLOSES) {
                    let call_body = &body[..body.len() - cut];
                    self.emit_closed_call(&name, call_body, name_streamed, calls);
                } else if name_streamed {
                    self.current_tool_id += 1;
                }
            }
        }
    }

    fn emit_closed_call(
        &mut self,
        name: &str,
        body: &str,
        name_streamed: bool,
        calls: &mut Vec<ToolCallItem>,
    ) {
        if !self.accepts_tool(name) {
            return;
        }
        let parameters = self.parse_arguments(name, body);
        let idx = self.current_tool_id;
        calls.push(ToolCallItem {
            tool_index: idx,
            name: if name_streamed {
                String::new()
            } else {
                name.to_owned()
            },
            parameters,
        });
        if name_streamed {
            self.incomplete_calls.remove(&idx);
        }
        self.current_tool_id += 1;
    }
}

impl ToolDetector for BeamToolDetector {
    fn has_tool_call(&self, text: &str) -> bool {
        if matches!(self.prefix_state, BeamPrefixState::InToolCall { .. }) {
            return true;
        }
        if !self.constrained {
            return find_tool_opener(text).is_some();
        }
        let mut rest = match &self.prefix_state {
            BeamPrefixState::InContent => return false,
            BeamPrefixState::InToolCall { .. } => return true,
            BeamPrefixState::InThinking => {
                let Some((close_pos, close_len)) = find_earliest_literal(text, THINK_CLOSES) else {
                    return false;
                };
                &text[close_pos + close_len..]
            }
            BeamPrefixState::Outside => text,
        };
        while !rest.is_empty() {
            let think_pos = rest.find(THINK_OPEN);
            let answer_pos = rest.find(CONTENT_OPEN);
            let tool_match = find_tool_opener(rest);
            let earliest = [
                think_pos.map(|p| (p, 0u8)),
                answer_pos.map(|p| (p, 1u8)),
                tool_match.map(|(p, _, _)| (p, 2u8)),
            ]
            .into_iter()
            .flatten()
            .min_by_key(|&(p, k)| (p, k));
            match earliest {
                Some((pos, 0)) => {
                    let after_open = &rest[pos + THINK_OPEN.len()..];
                    let Some((close_pos, close_len)) =
                        find_earliest_literal(after_open, THINK_CLOSES)
                    else {
                        return false;
                    };
                    rest = &after_open[close_pos + close_len..];
                }
                Some((_, 1)) => return false,
                Some((_, 2)) => return true,
                _ => return false,
            }
        }
        false
    }

    fn parse_non_stream(&self, text: &str) -> Parsed {
        let (state, ended_at_answer) = match &self.prefix_state {
            BeamPrefixState::InContent if self.constrained => (ToolState::Outside, true),
            BeamPrefixState::InThinking if self.constrained => (ToolState::InThinking, false),
            BeamPrefixState::InToolCall { tool_name, body } => (
                ToolState::InCall {
                    name: tool_name.clone(),
                    body: body.clone(),
                    name_streamed: false,
                },
                false,
            ),
            _ => (ToolState::Outside, false),
        };
        let mut detector = Self {
            known_tools: self.known_tools.clone(),
            constrained: self.constrained,
            json_keys: self.json_keys.clone(),
            forward_unknown: self.forward_unknown,
            prefix_state: self.prefix_state.clone(),
            state,
            buf: String::new(),
            ended_at_answer,
            current_tool_id: 0,
            incomplete_calls: HashSet::new(),
        };
        let mut normal = String::new();
        let mut calls = Vec::new();
        detector.feed(text, false, &mut normal, &mut calls);
        detector.finalize(&mut normal, &mut calls);
        (normal, calls)
    }

    fn parse_stream(&mut self, text: &str, flush: bool) -> Parsed {
        let mut normal = String::new();
        let mut calls = Vec::new();
        self.feed(text, true, &mut normal, &mut calls);
        if flush {
            if let ToolState::InCall {
                name,
                body,
                name_streamed,
            } = &mut self.state
                && !body.is_empty()
                && !*name_streamed
                && (self.known_tools.contains_key(name.as_str()) || self.forward_unknown)
            {
                let idx = self.current_tool_id;
                calls.push(ToolCallItem {
                    tool_index: idx,
                    name: name.clone(),
                    parameters: String::new(),
                });
                self.incomplete_calls.insert(idx);
                *name_streamed = true;
            }
            self.finalize(&mut normal, &mut calls);
        }
        (normal, calls)
    }

    #[cfg(feature = "openai")]
    fn has_incomplete_calls(&self) -> bool {
        !self.incomplete_calls.is_empty()
    }
}
