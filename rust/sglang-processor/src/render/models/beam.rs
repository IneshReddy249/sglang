use std::collections::HashMap;

use dynamo_renderer::{OAIChatLikeRequest, PromptFormatter};
use serde_json::Value;

use super::glm53::has_negative_zero;
use super::pydantic_dump::{continues_final_message, engine_message, parse_tool_arguments};
use super::qwen38::{template_args, template_tools};
use crate::render::RenderError;

const CONTEXT_TOKENS: &[&str] = &["bos_token", "eos_token", "unk_token"];
const MEDIA_PARTS: &[&str] = &[
    "image_url",
    "input_image",
    "video_url",
    "audio_url",
    "input_audio",
];

pub(crate) fn is_beam(template: &str) -> bool {
    template.contains("<|channel|>") && template.contains("<rfl:parameter")
}

pub(crate) fn render(
    formatter: &PromptFormatter,
    message_context: &str,
    mut request: Value,
    defaults: &HashMap<String, Value>,
    add_generation_prompt: Option<bool>,
) -> Result<(String, String), RenderError> {
    let Some(Value::Array(messages)) = request.get_mut("messages").map(Value::take) else {
        return Err("messages must be an array".into());
    };
    if messages.is_empty() {
        return Err("Messages cannot be empty.".into());
    }
    let continuing = continues_final_message(&request)?;
    if continuing && add_generation_prompt == Some(false) {
        return Err(
            "continue_final_message cannot be combined with add_generation_prompt=False".into(),
        );
    }
    if request["chat_template_kwargs"]
        .as_object()
        .is_some_and(|kwargs| kwargs.contains_key("chat_template"))
    {
        return Err("Request-supplied chat_template is not allowed.".into());
    }
    let mut args = template_args(&request, defaults)?;
    if !args.contains_key("reasoning_effort")
        && let Some(effort) = request["thinking"].get("effort").filter(|v| !v.is_null())
    {
        args.insert("reasoning_effort".into(), effort.clone());
    }
    if let Some(key) = CONTEXT_TOKENS.iter().find(|key| args.contains_key(**key)) {
        return Err(RenderError::Declined(format!("chat_template_kwargs.{key}")));
    }
    let tools = template_tools(&request)?;
    let mut messages: Vec<Value> = messages.into_iter().map(engine_message).collect();
    for message in &mut messages {
        parse_tool_arguments(message)?;
    }
    let mut messages = messages
        .into_iter()
        .map(template_message)
        .collect::<Result<Vec<_>, _>>()?;
    let prefix = if add_generation_prompt.is_some() && !continuing {
        String::new()
    } else {
        split_beam_continuation(&mut messages, continuing)
    };
    if messages.is_empty() {
        return Err("no messages to render".into());
    }
    if messages
        .iter()
        .chain(tools.iter().flatten())
        .any(has_negative_zero)
    {
        return Err(RenderError::Declined("-0".into()));
    }
    let PromptFormatter::OAI(formatter) = formatter;
    args.insert(message_context.into(), Value::Array(messages));
    let prompt = formatter
        .render(&BeamTemplateRequest {
            tools,
            args,
            add_generation_prompt: add_generation_prompt.unwrap_or(true),
        })
        .map_err(|error| format!("{error:#}"))?;
    Ok((prompt, prefix))
}

fn split_beam_continuation(messages: &mut Vec<Value>, continuing: bool) -> String {
    let Some(last) = messages.last_mut().filter(|m| m["role"] == "assistant") else {
        return String::new();
    };
    let Some(content) = last["content"].as_str().map(str::to_owned) else {
        return String::new();
    };
    if continuing {
        messages.pop();
        return content;
    }
    if last["reasoning_content"].is_null() {
        *last = serde_json::json!({"role": "user", "content": content});
    }
    String::new()
}

fn template_message(mut message: Value) -> Result<Value, RenderError> {
    if let Some(fields) = message.as_object_mut() {
        fields.remove("tools");
    }
    let Some(parts) = message["content"].as_array() else {
        return Ok(message);
    };
    let mut texts = Vec::new();
    for part in parts {
        match part["type"].as_str() {
            Some("text" | "input_text") => {
                if let Some(text) = part["text"].as_str() {
                    texts.push(text);
                }
            }
            Some(kind) if MEDIA_PARTS.contains(&kind) => {
                return Err(RenderError::Declined("Beam media".into()));
            }
            _ => {}
        }
    }
    message["content"] = texts.join(" ").into();
    Ok(message)
}

struct BeamTemplateRequest {
    tools: Option<Vec<Value>>,
    args: HashMap<String, Value>,
    add_generation_prompt: bool,
}

impl OAIChatLikeRequest for BeamTemplateRequest {
    fn model(&self) -> String {
        String::new()
    }

    fn messages(&self) -> minijinja::Value {
        minijinja::Value::from(Vec::<minijinja::Value>::new())
    }

    fn tools(&self) -> Option<minijinja::Value> {
        self.tools.as_ref().map(minijinja::Value::from_serialize)
    }

    fn should_add_generation_prompt(&self) -> bool {
        self.add_generation_prompt
    }

    fn chat_template_args(&self) -> Option<&HashMap<String, Value>> {
        Some(&self.args)
    }
}
