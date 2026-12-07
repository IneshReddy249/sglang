use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use serde_json::{Map, Value};
use sglang_api_types::api::v1::SamplingParams;

use super::{OpenAiSettings, OpenAiTokenizer, Unsupported};
use crate::beam_format::{
    BEAM_MESSAGE_START_SUFFIX, BEAM_TOOL_CLOSE_TOKEN, BeamGrammarStart, BeamStopSettlementConfig,
    CONTENT_OPEN, REASONING_IN_GRAMMAR_KEY, beam_answer_rest_structural_tag_for_prefix,
    beam_json_answer_structural_tag, beam_json_param_keys, beam_starts_message,
    beam_tool_choice_structural_tag_opt, beam_turn_structural_tag, settle_beam_stop,
};

pub(super) enum BeamToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

pub(super) fn parse_tool_choice(choice: Option<&Value>) -> Result<BeamToolChoice, Unsupported> {
    match choice {
        None | Some(Value::Null) => Ok(BeamToolChoice::Auto),
        Some(Value::String(s)) if s == "auto" => Ok(BeamToolChoice::Auto),
        Some(Value::String(s)) if s == "none" => Ok(BeamToolChoice::None),
        Some(Value::String(s)) if s == "required" => Ok(BeamToolChoice::Required),
        Some(Value::Object(obj)) if obj.get("type").and_then(Value::as_str) == Some("function") => {
            let Some(name) = obj
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
            else {
                return Err(Unsupported("tool_choice"));
            };
            Ok(BeamToolChoice::Named(name.to_owned()))
        }
        _ => Err(Unsupported("tool_choice")),
    }
}

pub(super) fn validate_tool_choice(
    choice: &BeamToolChoice,
    tool_names: Option<&[String]>,
) -> Result<(), Unsupported> {
    match (choice, tool_names) {
        (BeamToolChoice::Required, None) | (BeamToolChoice::Required, Some([])) => {
            Err(Unsupported("tool_choice"))
        }
        (BeamToolChoice::Named(_), None) => Err(Unsupported("tool_choice")),
        (BeamToolChoice::Named(name), Some(names)) if !names.iter().any(|n| n == name) => {
            Err(Unsupported("tool_choice"))
        }
        _ => Ok(()),
    }
}

pub(super) struct BeamLowerContext<'a> {
    pub(super) settings: &'a OpenAiSettings,
    pub(super) reasoning_parser: Option<&'a str>,
    pub(super) tool_call_parser: Option<&'a str>,
    pub(super) has_tools: bool,
    pub(super) tool_choice: &'a BeamToolChoice,
    pub(super) tool_definitions: Option<&'a [Value]>,
    pub(super) tool_parsing: Option<&'a (String, Vec<Value>)>,
    pub(super) parallel_tool_calls: bool,
    pub(super) thinking: bool,
    pub(super) continuation_message: Option<&'a Value>,
    pub(super) rendered_prompt: Option<String>,
    pub(super) no_stop_trim: bool,
    pub(super) caller_stop_token_ids: Vec<i64>,
    pub(super) tokenizer: Option<&'a Arc<dyn OpenAiTokenizer>>,
}

pub(super) struct BeamLowering {
    pub(super) clear_require_reasoning: bool,
    pub(super) constrained: bool,
    pub(super) skip_tool_extraction: bool,
    pub(super) json_keys: HashMap<String, HashSet<String>>,
    pub(super) grammar_start: Option<BeamGrammarStart>,
    pub(super) prompt_prefix: String,
    pub(super) stream_state: BeamStreamState,
}

pub(super) struct BeamStreamState {
    settlement: BeamStopSettlementConfig,
    raw_output: HashMap<u64, String>,
}

impl BeamStreamState {
    pub(super) fn holds_calls(&self) -> bool {
        self.settlement.holds_calls()
    }

    pub(super) fn prompt_prefix(&self) -> &str {
        &self.settlement.prompt_prefix
    }

    pub(super) fn settle_unary(
        &self,
        text: &mut String,
        finish_type: Option<&str>,
        matched_stop: &Value,
        tool_defs: &[Value],
    ) {
        if self.settlement.active() {
            let full_raw = text.clone();
            settle_beam_stop(
                &self.settlement,
                text,
                &full_raw,
                finish_type,
                matched_stop.as_i64(),
                tool_defs,
            );
        }
    }

    pub(super) fn settle_stream(
        &mut self,
        index: u64,
        delta: &mut String,
        finish_type: Option<&str>,
        matched_stop: &Value,
        tool_defs: &[Value],
    ) {
        if !self.settlement.active() {
            return;
        }
        let full_raw = {
            let full = self.raw_output.entry(index).or_default();
            full.push_str(delta);
            finish_type.is_some().then(|| full.clone())
        };
        if let Some(full_raw) = full_raw {
            settle_beam_stop(
                &self.settlement,
                delta,
                &full_raw,
                finish_type,
                matched_stop.as_i64(),
                tool_defs,
            );
        }
    }
}

fn flatten_text_content(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| (p["type"] == "text").then(|| p["text"].as_str()).flatten())
            .collect::<Vec<_>>()
            .join(" "),
        _ => String::new(),
    }
}

fn set_reasoning_in_grammar(sampling: &mut SamplingParams) {
    let mut params = sampling
        .custom_params
        .as_deref()
        .and_then(|s| serde_json::from_str::<Map<String, Value>>(s).ok())
        .unwrap_or_default();
    params.insert(REASONING_IN_GRAMMAR_KEY.to_owned(), Value::Bool(true));
    sampling.custom_params = Some(serde_json::to_string(&params).expect("JSON object"));
}

pub(super) fn lower(
    ctx: BeamLowerContext<'_>,
    sampling: &mut SamplingParams,
) -> Result<BeamLowering, Unsupported> {
    let is_beam = ctx.reasoning_parser == Some("beam")
        || (ctx.tool_call_parser == Some("beam") && ctx.has_tools);
    if is_beam {
        sampling.spaces_between_special_tokens = Some(false);
    }
    let fallback_prev = ctx
        .continuation_message
        .map(|last| flatten_text_content(&last["content"]));
    let prompt_prefix = ctx
        .rendered_prompt
        .unwrap_or_else(|| match fallback_prev.as_deref() {
            Some(prev) if !prev.is_empty() && ctx.reasoning_parser == Some("beam") => {
                format!("{BEAM_MESSAGE_START_SUFFIX}{CONTENT_OPEN}{prev}")
            }
            Some(prev) if !prev.is_empty() => format!("{BEAM_MESSAGE_START_SUFFIX}{prev}"),
            _ => BEAM_MESSAGE_START_SUFFIX.to_owned(),
        });
    let starts_message = beam_starts_message(&prompt_prefix);
    let mut grammar_start: Option<BeamGrammarStart> = None;
    let mut tool_grammar = false;
    let mut clear_require_reasoning = false;

    let extract_tools = || -> Vec<(&str, Option<&Value>, bool)> {
        ctx.tool_definitions
            .filter(|_| ctx.has_tools && ctx.tool_call_parser == Some("beam"))
            .map(|defs| {
                defs.iter()
                    .filter_map(|def| {
                        let func = def.get("function")?;
                        let name = func.get("name")?.as_str()?;
                        let params = func.get("parameters").filter(|v| !v.is_null());
                        let strict = func.get("strict").and_then(Value::as_bool).unwrap_or(false);
                        Some((name, params, strict))
                    })
                    .collect()
            })
            .unwrap_or_default()
    };

    let no_output_constraint = [
        &sampling.regex,
        &sampling.ebnf,
        &sampling.json_schema,
        &sampling.structural_tag,
    ]
    .iter()
    .all(|value| value.as_deref().is_none_or(str::is_empty));
    let explicit_non_parallel =
        ctx.tool_call_parser == Some("beam") && ctx.has_tools && !ctx.parallel_tool_calls;
    let explicit_strict_tools = ctx.tool_call_parser == Some("beam")
        && ctx.has_tools
        && ctx.tool_definitions.is_some_and(|defs| {
            defs.iter()
                .any(|def| def["function"]["strict"].as_bool() == Some(true))
        });
    if (explicit_non_parallel || explicit_strict_tools)
        && [
            !sampling.regex.as_deref().is_none_or(str::is_empty),
            !sampling.ebnf.as_deref().is_none_or(str::is_empty),
            !sampling.structural_tag.as_deref().is_none_or(str::is_empty),
        ]
        .into_iter()
        .any(|set| set)
    {
        return Err(Unsupported("tool_choice"));
    }

    let is_forced_tool = ctx.tool_call_parser == Some("beam")
        && matches!(
            ctx.tool_choice,
            BeamToolChoice::Required | BeamToolChoice::Named(_)
        );
    let json_answer = !is_forced_tool
        && sampling
            .json_schema
            .as_deref()
            .is_some_and(|s| !s.is_empty());
    if is_forced_tool {
        if !no_output_constraint {
            return Err(Unsupported("tool_choice"));
        }
        let all_tools = extract_tools();
        let (selected, parallel): (Vec<_>, bool) = match ctx.tool_choice {
            BeamToolChoice::Named(name) => (
                all_tools
                    .into_iter()
                    .filter(|(tname, _, _)| *tname == name.as_str())
                    .collect(),
                false,
            ),
            _ => (all_tools, ctx.parallel_tool_calls),
        };
        if selected.is_empty() {
            return Err(Unsupported("tool_choice"));
        }
        let include_thinking =
            ctx.thinking && ctx.reasoning_parser == Some("beam") && starts_message;
        let tag = beam_tool_choice_structural_tag_opt(&selected, parallel, include_thinking)
            .map_err(|_| Unsupported("invalid_request"))?
            .ok_or(Unsupported("tool_choice"))?;
        sampling.structural_tag = Some(tag);
        tool_grammar = true;
        if include_thinking {
            set_reasoning_in_grammar(sampling);
        }
    } else if ctx.reasoning_parser == Some("beam")
        && ctx.thinking
        && sampling.structural_tag.is_none()
        && let Some(schema) = sampling.json_schema.as_deref().filter(|s| !s.is_empty())
    {
        let beam_tools = extract_tools();
        let mut from_start = starts_message;
        let mut tag = beam_json_answer_structural_tag(
            schema,
            &beam_tools,
            ctx.parallel_tool_calls,
            from_start,
        )
        .map_err(|_| Unsupported("invalid_request"))?;
        if tag.is_none() && from_start {
            from_start = false;
            tag = beam_json_answer_structural_tag(
                schema,
                &beam_tools,
                ctx.parallel_tool_calls,
                false,
            )
            .map_err(|_| Unsupported("invalid_request"))?;
        }
        if let Some(tag) = tag {
            grammar_start = Some(BeamGrammarStart::AtAnswer);
            sampling.json_schema = None;
            sampling.structural_tag = Some(tag);
            if from_start {
                set_reasoning_in_grammar(sampling);
            }
        } else {
            grammar_start = Some(BeamGrammarStart::AfterReasoning);
        }
    } else if ctx.reasoning_parser == Some("beam")
        && !ctx.thinking
        && sampling.structural_tag.is_none()
        && sampling
            .json_schema
            .as_deref()
            .is_some_and(|s| !s.is_empty())
    {
        grammar_start = Some(BeamGrammarStart::FromStart);
    } else if ctx.tool_call_parser == Some("beam")
        && no_output_constraint
        && (explicit_non_parallel
            || explicit_strict_tools
            || (ctx.settings.grammar_backend.as_deref() == Some("xgrammar")
                && ctx.settings.enable_response_template_turn_grammar != Some(false)))
    {
        if let Some(rest_tag) = beam_answer_rest_structural_tag_for_prefix(&prompt_prefix) {
            sampling.structural_tag = Some(rest_tag);
            tool_grammar = true;
            clear_require_reasoning = true;
        } else {
            let beam_tools = extract_tools();
            let include_thinking =
                ctx.thinking && ctx.reasoning_parser == Some("beam") && starts_message;
            let tag =
                beam_turn_structural_tag(&beam_tools, ctx.parallel_tool_calls, include_thinking)
                    .map_err(|_| Unsupported("invalid_request"))?;
            sampling.structural_tag = Some(tag);
            tool_grammar = true;
            if include_thinking {
                set_reasoning_in_grammar(sampling);
            }
        }
    }

    let constrained = tool_grammar || grammar_start == Some(BeamGrammarStart::AtAnswer);
    let skip_tool_extraction = ctx.tool_call_parser == Some("beam")
        && json_answer
        && grammar_start != Some(BeamGrammarStart::AtAnswer);
    let json_keys = if constrained {
        ctx.tool_parsing
            .map(|(_, defs)| beam_json_param_keys(defs))
            .unwrap_or_default()
    } else {
        HashMap::new()
    };
    let call_token_id = (ctx.tool_call_parser == Some("beam"))
        .then(|| {
            ctx.tokenizer
                .and_then(|t| t.token_id(BEAM_TOOL_CLOSE_TOKEN))
                .map(i64::from)
        })
        .flatten();
    let settlement = BeamStopSettlementConfig {
        tool_grammar,
        grammar_start,
        no_stop_trim: ctx.no_stop_trim,
        call_token_id,
        caller_stop_token_ids: ctx.caller_stop_token_ids,
        prompt_prefix: prompt_prefix.clone(),
    };
    Ok(BeamLowering {
        clear_require_reasoning,
        constrained,
        skip_tool_extraction,
        json_keys,
        grammar_start,
        prompt_prefix,
        stream_state: BeamStreamState {
            settlement,
            raw_output: HashMap::new(),
        },
    })
}
