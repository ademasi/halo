//! OpenAI and Anthropic messages in the backend's canonical form (see the
//! [`crate::chat`] module docs).

use std::collections::HashMap;

use base64::Engine;
use serde_json::{Value, json};

/// A chat request in the backend's terms.
#[derive(Debug, Default)]
pub struct Prompt {
    pub messages: Vec<Value>,
    /// Canonical tool definitions (see [`crate::toolcall`]).
    pub tools: Vec<Value>,
    /// Encoded images, in the order of the `{"type":"image"}` parts.
    pub frames: Vec<Vec<u8>>,
}

impl Prompt {
    /// Put `text` first as the system message when the request has none;
    /// an empty `text` adds nothing.
    pub fn default_system(&mut self, text: &str) {
        let has_system = self.messages.first().is_some_and(|m| m["role"] == "system");
        if !text.is_empty() && !has_system {
            self.messages.insert(0, json!({"role": "system", "content": text}));
        }
    }
}

enum Part {
    Text(String),
    Image(Vec<u8>),
}

#[derive(Default)]
struct Builder {
    system: Vec<String>,
    messages: Vec<Value>,
    frames: Vec<Vec<u8>>,
    /// tool call id → function name, so tool results can carry the name.
    tool_names: HashMap<String, String>,
}

impl Builder {
    fn user(&mut self, parts: Vec<Part>) {
        let has_image = parts.iter().any(|p| matches!(p, Part::Image(_)));
        let content = if has_image {
            let items = parts
                .into_iter()
                .map(|p| match p {
                    Part::Text(t) => json!({"type": "text", "text": t}),
                    Part::Image(bytes) => {
                        self.frames.push(bytes);
                        json!({"type": "image"})
                    }
                })
                .collect();
            Value::Array(items)
        } else {
            Value::String(join_text(parts))
        };
        self.messages.push(json!({"role": "user", "content": content}));
    }

    fn assistant(&mut self, text: String, calls: Vec<(String, String, Value)>) {
        let mut msg = json!({"role": "assistant", "content": text});
        if !calls.is_empty() {
            let calls: Vec<Value> = calls
                .into_iter()
                .map(|(id, name, arguments)| {
                    self.tool_names.insert(id.clone(), name.clone());
                    json!({"id": id, "type": "function", "function": {"name": name, "arguments": arguments}})
                })
                .collect();
            msg["tool_calls"] = calls.into();
        }
        self.messages.push(msg);
    }

    fn tool_result(&mut self, id: &str, name: Option<&str>, content: String) {
        let name = name
            .or_else(|| self.tool_names.get(id).map(String::as_str))
            .unwrap_or("");
        self.messages
            .push(json!({"role": "tool", "tool_call_id": id, "name": name, "content": content}));
    }

    fn finish(self, tools: Vec<Value>) -> Prompt {
        let mut messages = Vec::with_capacity(self.messages.len() + 1);
        if !self.system.is_empty() {
            messages.push(json!({"role": "system", "content": self.system.join("\n\n")}));
        }
        messages.extend(self.messages);
        Prompt {
            messages,
            tools,
            frames: self.frames,
        }
    }
}

fn join_text(parts: Vec<Part>) -> String {
    let texts: Vec<String> = parts
        .into_iter()
        .filter_map(|p| match p {
            Part::Text(t) => Some(t),
            Part::Image(_) => None,
        })
        .collect();
    texts.join("\n")
}

fn text_only(parts: Vec<Part>, what: &str) -> Result<String, String> {
    if parts.iter().any(|p| matches!(p, Part::Image(_))) {
        return Err(format!("{what} cannot contain images"));
    }
    Ok(join_text(parts))
}

fn str_field<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str)
}

/// OpenAI `messages` (string or parts content, `tool_calls`, `tool` role).
pub fn from_openai(messages: &[Value], tools: Vec<Value>) -> Result<Prompt, String> {
    let mut b = Builder::default();
    for (i, m) in messages.iter().enumerate() {
        let at = format!("messages[{i}]");
        let role = str_field(m, "role").ok_or_else(|| format!("{at}: missing \"role\""))?;
        let parts = openai_parts(m.get("content").unwrap_or(&Value::Null), &at)?;
        match role {
            "system" | "developer" => b.system.push(text_only(parts, &at)?),
            "user" => b.user(parts),
            "assistant" => {
                let calls = m
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .map_or(&[][..], Vec::as_slice);
                let calls = calls.iter().map(openai_call).collect::<Result<_, _>>()?;
                b.assistant(text_only(parts, &at)?, calls);
            }
            "tool" | "function" => {
                let id = str_field(m, "tool_call_id").unwrap_or("");
                b.tool_result(id, str_field(m, "name"), text_only(parts, &at)?);
            }
            other => return Err(format!("{at}: unknown role \"{other}\"")),
        }
    }
    Ok(b.finish(tools))
}

fn openai_parts(content: &Value, at: &str) -> Result<Vec<Part>, String> {
    match content {
        Value::Null => Ok(Vec::new()),
        Value::String(s) => Ok(vec![Part::Text(s.clone())]),
        Value::Array(parts) => parts
            .iter()
            .map(|p| match str_field(p, "type") {
                Some("text" | "input_text") => Ok(Part::Text(str_field(p, "text").unwrap_or("").into())),
                Some("refusal") => Ok(Part::Text(str_field(p, "refusal").unwrap_or("").into())),
                Some("image_url") => {
                    let url = p["image_url"].get("url").unwrap_or(&p["image_url"]);
                    let url = url.as_str().ok_or_else(|| format!("{at}: image_url without a url"))?;
                    data_uri(url).map(Part::Image).map_err(|e| format!("{at}: {e}"))
                }
                Some(other) => Err(format!("{at}: content part \"{other}\" is not supported")),
                None => Err(format!("{at}: content part without a \"type\"")),
            })
            .collect(),
        _ => Err(format!("{at}: content must be a string or a list of parts")),
    }
}

fn openai_call(call: &Value) -> Result<(String, String, Value), String> {
    let f = &call["function"];
    let name = str_field(f, "name").ok_or("tool_calls[].function.name is missing")?;
    let arguments = match &f["arguments"] {
        Value::String(s) if s.trim().is_empty() => json!({}),
        Value::String(s) => serde_json::from_str(s).unwrap_or_else(|_| Value::String(s.clone())),
        Value::Null => json!({}),
        other => other.clone(),
    };
    Ok((str_field(call, "id").unwrap_or("").into(), name.into(), arguments))
}

/// Anthropic `system` + `messages` (text, image, tool_use, tool_result blocks).
pub fn from_anthropic(system: Option<&Value>, messages: &[Value], tools: Vec<Value>) -> Result<Prompt, String> {
    let mut b = Builder::default();
    match system {
        None | Some(Value::Null) => {}
        Some(s) => {
            let text = text_only(anthropic_blocks(s, "system")?, "system")?;
            if !text.is_empty() {
                b.system.push(text);
            }
        }
    }
    for (i, m) in messages.iter().enumerate() {
        let at = format!("messages[{i}]");
        let content = m.get("content").unwrap_or(&Value::Null);
        match str_field(m, "role") {
            Some("user") => {
                let mut parts = Vec::new();
                for block in anthropic_list(content) {
                    if str_field(&block, "type") == Some("tool_result") {
                        let id = str_field(&block, "tool_use_id").unwrap_or("");
                        let mut text = text_only(anthropic_blocks(&block["content"], &at)?, "tool_result")?;
                        if block["is_error"] == true {
                            text = format!("Error: {text}");
                        }
                        b.tool_result(id, None, text);
                    } else {
                        parts.extend(anthropic_blocks(&block, &at)?);
                    }
                }
                if !parts.is_empty() {
                    b.user(parts);
                }
            }
            Some("assistant") => {
                let mut texts = Vec::new();
                let mut calls = Vec::new();
                for block in anthropic_list(content) {
                    match str_field(&block, "type") {
                        Some("tool_use") => calls.push((
                            str_field(&block, "id").unwrap_or("").to_owned(),
                            str_field(&block, "name").unwrap_or("").to_owned(),
                            block.get("input").cloned().unwrap_or_else(|| json!({})),
                        )),
                        Some("thinking" | "redacted_thinking") => {}
                        _ => texts.extend(anthropic_blocks(&block, &at)?),
                    }
                }
                b.assistant(text_only(texts, &at)?, calls);
            }
            Some(other) => return Err(format!("{at}: unknown role \"{other}\" (user or assistant)")),
            None => return Err(format!("{at}: missing \"role\"")),
        }
    }
    Ok(b.finish(tools))
}

/// A content value as a list of blocks: a string is one text block.
fn anthropic_list(content: &Value) -> Vec<Value> {
    match content {
        Value::String(s) => vec![json!({"type": "text", "text": s})],
        Value::Array(blocks) => blocks.clone(),
        Value::Null => Vec::new(),
        other => vec![other.clone()],
    }
}

/// Text and image blocks as parts.
fn anthropic_blocks(content: &Value, at: &str) -> Result<Vec<Part>, String> {
    anthropic_list(content)
        .iter()
        .map(|block| match str_field(block, "type").unwrap_or("") {
            "text" => Ok(Part::Text(str_field(block, "text").unwrap_or("").into())),
            "image" => {
                let src = &block["source"];
                if str_field(src, "type") != Some("base64") {
                    return Err(format!("{at}: only base64 image sources are supported"));
                }
                let data = base64_decode(str_field(src, "data").unwrap_or("")).map_err(|e| format!("{at}: {e}"))?;
                Ok(Part::Image(data))
            }
            other => Err(format!("{at}: content block \"{other}\" is not supported here")),
        })
        .collect()
}

/// The bytes of a `data:…;base64,…` URI.
pub fn data_uri(url: &str) -> Result<Vec<u8>, String> {
    let Some(rest) = url.strip_prefix("data:") else {
        return Err("image URLs are not fetched: send the image inline as a data: URI (base64)".into());
    };
    let (meta, data) = rest.split_once(',').ok_or("malformed data: URI")?;
    if !meta.ends_with(";base64") {
        return Err("data: URIs must be base64-encoded".into());
    }
    base64_decode(data)
}

pub fn base64_decode(data: &str) -> Result<Vec<u8>, String> {
    let clean: String = data.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    base64::engine::general_purpose::STANDARD
        .decode(clean)
        .map_err(|e| format!("invalid base64 image: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PNG_URI: &str = "data:image/png;base64,iVBORw0KGgo=";

    #[test]
    fn openai_messages() {
        let messages = vec![
            json!({"role": "system", "content": "be brief"}),
            json!({"role": "developer", "content": [{"type": "text", "text": "and kind"}]}),
            json!({"role": "user", "content": [{"type": "text", "text": "what?"}, {"type": "image_url", "image_url": {"url": PNG_URI}}]}),
            json!({"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "look", "arguments": "{\"x\":1}"}}]}),
            json!({"role": "tool", "tool_call_id": "call_1", "content": "a cat"}),
        ];
        let p = from_openai(&messages, vec![]).unwrap();
        assert_eq!(
            p.messages[0],
            json!({"role": "system", "content": "be brief\n\nand kind"})
        );
        assert_eq!(
            p.messages[1]["content"],
            json!([{"type": "text", "text": "what?"}, {"type": "image"}])
        );
        assert_eq!(p.frames, vec![vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]]);
        assert_eq!(p.messages[2]["tool_calls"][0]["function"]["arguments"], json!({"x": 1}));
        assert_eq!(
            p.messages[3],
            json!({"role": "tool", "tool_call_id": "call_1", "name": "look", "content": "a cat"})
        );
        let bad = from_openai(
            &[json!({"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x/y.png"}}]})],
            vec![],
        );
        assert!(bad.unwrap_err().contains("data: URI"));
        assert!(from_openai(&[json!({"role": "wizard", "content": "x"})], vec![]).is_err());
    }

    #[test]
    fn a_default_system_prompt_only_when_there_is_none() {
        let mut p = from_openai(&[json!({"role": "user", "content": "hi"})], vec![]).unwrap();
        p.default_system("");
        assert_eq!(p.messages.len(), 1);
        p.default_system("Be brief.");
        assert_eq!(p.messages[0], json!({"role": "system", "content": "Be brief."}));
        p.default_system("Other.");
        assert_eq!((p.messages.len(), &p.messages[0]["content"]), (2, &json!("Be brief.")));
        let mut own = from_anthropic(
            Some(&json!("Mine.")),
            &[json!({"role": "user", "content": "hi"})],
            vec![],
        )
        .unwrap();
        own.default_system("Be brief.");
        assert_eq!(own.messages[0]["content"], "Mine.");
    }

    #[test]
    fn anthropic_messages() {
        let system = json!([{"type": "text", "text": "sys"}]);
        let messages = vec![
            json!({"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}, {"type": "text", "text": "hi"}]}),
            json!({"role": "assistant", "content": [{"type": "text", "text": "checking"}, {"type": "tool_use", "id": "toolu_1", "name": "look", "input": {"q": 2}}]}),
            json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "boom"}], "is_error": true}, {"type": "text", "text": "and?"}]}),
        ];
        let p = from_anthropic(Some(&system), &messages, vec![]).unwrap();
        assert_eq!(p.messages[0], json!({"role": "system", "content": "sys"}));
        assert_eq!(p.messages[1]["content"][0], json!({"type": "image"}));
        assert_eq!(p.frames.len(), 1);
        assert_eq!(p.messages[2]["content"], "checking");
        assert_eq!(p.messages[2]["tool_calls"][0]["function"]["arguments"], json!({"q": 2}));
        assert_eq!(p.messages[3]["name"], "look");
        assert_eq!(p.messages[3]["content"], "Error: boom");
        assert_eq!(p.messages[4], json!({"role": "user", "content": "and?"}));
        let url =
            json!([{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": "https://x"}}]}]);
        assert!(from_anthropic(None, url.as_array().unwrap(), vec![]).is_err());
    }
}
