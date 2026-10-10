//! Shaping OpenAI-style messages for the Hailo chat templates, and stop
//! sequences applied to the streamed text.

use serde_json::{Map, Value, json};

use crate::{Error, Result};

const IMAGE_TYPES: [&str; 3] = ["image", "image_url", "input_image"];

fn parse(message: &str) -> Result<Map<String, Value>> {
    match serde_json::from_str(message) {
        Ok(Value::Object(m)) => Ok(m),
        _ => Err(Error::Unsupported(format!(
            "message is not a JSON object: {message:.80}"
        ))),
    }
}

fn is_image(part: &Value) -> bool {
    part.get("type")
        .and_then(Value::as_str)
        .is_some_and(|t| IMAGE_TYPES.contains(&t))
}

fn part_text(part: &Value) -> Option<&str> {
    part.as_str().or_else(|| part.get("text").and_then(Value::as_str))
}

/// Parses tool schemas (one JSON object each).
pub(super) fn tools(tools: &[String]) -> Result<Vec<Value>> {
    tools.iter().map(|t| parse(t).map(Value::Object)).collect()
}

/// Text-model messages: list content becomes one string (text parts joined
/// with newlines, images dropped); the text templates only take strings.
pub(super) fn text_messages(messages: &[String]) -> Result<Vec<Value>> {
    messages
        .iter()
        .map(|m| {
            let mut m = parse(m)?;
            if let Some(Value::Array(parts)) = m.get("content") {
                let text: Vec<&str> = parts.iter().filter(|p| !is_image(p)).filter_map(part_text).collect();
                m.insert("content".into(), text.join("\n").into());
            }
            Ok(Value::Object(m))
        })
        .collect()
}

/// VLM messages: content always a list of `text`/`image` parts, every image
/// part (OpenAI `image_url`, Anthropic `image`, …) reduced to the bare
/// `{"type":"image"}` placeholder the template expects, one per frame, and
/// placed before the message's text as in Hailo's own VLM example (OpenAI
/// clients usually send the question first). When the messages carry no
/// image parts, the frames are placed at the start of the last user message.
/// `frames: None` takes the messages' own image count. Returns the messages
/// and the number of images.
pub(super) fn vision_messages(messages: &[String], frames: Option<usize>) -> Result<(Vec<Value>, usize)> {
    let mut parsed = messages.iter().map(|m| parse(m)).collect::<Result<Vec<_>>>()?;
    let mut images = 0;
    for m in &mut parsed {
        let parts = match m.remove("content") {
            Some(Value::String(s)) => vec![json!({"type": "text", "text": s})],
            Some(Value::Array(parts)) => {
                let (pictures, texts): (Vec<Value>, Vec<Value>) = parts.into_iter().partition(is_image);
                images += pictures.len();
                let texts = texts
                    .iter()
                    .filter_map(|p| part_text(p).map(|t| json!({"type": "text", "text": t})));
                std::iter::repeat_n(json!({"type": "image"}), pictures.len())
                    .chain(texts)
                    .collect()
            }
            Some(other) if !other.is_null() => vec![json!({"type": "text", "text": other.to_string()})],
            _ => Vec::new(),
        };
        m.insert("content".into(), parts.into());
    }
    let frames = frames.unwrap_or(images);
    if images == 0 && frames > 0 {
        let last_user = parsed
            .iter_mut()
            .rev()
            .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
            .ok_or_else(|| Error::Unsupported("images need a user message".into()))?;
        if let Some(Value::Array(parts)) = last_user.get_mut("content") {
            parts.splice(0..0, std::iter::repeat_n(json!({"type": "image"}), frames));
        }
        images = frames;
    }
    if images != frames {
        return Err(Error::Unsupported(format!(
            "the messages reference {images} images but {frames} were attached"
        )));
    }
    Ok((parsed.into_iter().map(Value::Object).collect(), images))
}

/// Qwen's tool instructions, as its chat templates write them into the
/// system prompt when `tools` is set (Qwen2.5, Qwen3, Qwen3-VL).
const QWEN_TOOLS_HEAD: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
const QWEN_TOOLS_TAIL: &str = "\n</tools>\n\nFor each function call, return a json object with function name and \
arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": \
<args-json-object>}\n</tool_call>";

/// Render `tools` into the system message of VLM `messages` (content as
/// parts) exactly as the Qwen3-VL template does when it gets them: the
/// system text, a blank line, then the tool block. No-op without tools.
pub(super) fn tools_into_system(messages: &mut Vec<Value>, tools: &[Value]) {
    if tools.is_empty() {
        return;
    }
    let mut block = QWEN_TOOLS_HEAD.to_owned();
    for t in tools {
        block.push('\n');
        block.push_str(&t.to_string());
    }
    block.push_str(QWEN_TOOLS_TAIL);
    let system = messages
        .first()
        .filter(|m| m.get("role").and_then(Value::as_str) == Some("system"));
    let text = match system.and_then(|m| m.get("content")) {
        Some(Value::Array(parts)) => {
            let texts: Vec<&str> = parts.iter().filter_map(part_text).collect();
            format!("{}\n\n{block}", texts.concat())
        }
        Some(Value::String(s)) => format!("{s}\n\n{block}"),
        _ => block,
    };
    let content = json!([{"type": "text", "text": text}]);
    match system {
        Some(_) => messages[0]["content"] = content,
        None => messages.insert(0, json!({"role": "system", "content": content})),
    }
}

/// Holds back streamed text that could be the start of a stop sequence and
/// reports when one completes (the stop text itself is never emitted).
pub(super) struct StopFilter<'a> {
    stops: Vec<&'a str>,
    held: String,
}

impl<'a> StopFilter<'a> {
    pub(super) fn new(stops: &'a [String]) -> Self {
        Self {
            stops: stops.iter().map(String::as_str).filter(|s| !s.is_empty()).collect(),
            held: String::new(),
        }
    }

    /// Feeds one delta; returns the text that is safe to emit and whether a
    /// stop sequence was hit (generation should end).
    pub(super) fn push(&mut self, delta: &str) -> (String, bool) {
        self.held.push_str(delta);
        if let Some(cut) = self.stops.iter().filter_map(|s| self.held.find(s)).min() {
            self.held.truncate(cut);
            return (std::mem::take(&mut self.held), true);
        }
        let keep_from = self
            .held
            .char_indices()
            .map(|(i, _)| i)
            .find(|&i| self.stops.iter().any(|s| s.starts_with(&self.held[i..])))
            .unwrap_or(self.held.len());
        let rest = self.held.split_off(keep_from);
        (std::mem::replace(&mut self.held, rest), false)
    }

    /// Text still held back when generation ends without a stop.
    pub(super) fn finish(self) -> String {
        self.held
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obj(s: &str) -> Value {
        serde_json::from_str(s).unwrap()
    }

    #[test]
    fn text_messages_flatten_parts() {
        let out = text_messages(&[
            r#"{"role":"system","content":"Be brief."}"#.into(),
            r#"{"role":"user","content":[{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"data:x"}},{"type":"text","text":"b"}]}"#.into(),
            r#"{"role":"assistant","content":null,"tool_calls":[{"id":"1"}]}"#.into(),
        ])
        .unwrap();
        assert_eq!(out[0], obj(r#"{"role":"system","content":"Be brief."}"#));
        assert_eq!(out[1], obj(r#"{"role":"user","content":"a\nb"}"#));
        assert_eq!(out[2]["tool_calls"][0]["id"], "1");
        assert!(text_messages(&["not json".into()]).is_err());
    }

    #[test]
    fn vision_messages_use_placeholders() {
        let msgs = [r#"{"role":"user","content":[{"type":"text","text":"what?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}"#.to_string()];
        let (out, images) = vision_messages(&msgs, Some(1)).unwrap();
        assert_eq!(images, 1);
        assert_eq!(
            out[0],
            obj(r#"{"role":"user","content":[{"type":"image"},{"type":"text","text":"what?"}]}"#),
            "the image goes first"
        );
        assert_eq!(vision_messages(&msgs, None).unwrap().1, 1);
        assert!(vision_messages(&msgs, Some(0)).is_err());
    }

    #[test]
    fn vision_messages_insert_missing_images() {
        let (out, images) = vision_messages(
            &[
                r#"{"role":"user","content":"first"}"#.into(),
                r#"{"role":"assistant","content":"ok"}"#.into(),
                r#"{"role":"user","content":"describe"}"#.into(),
            ],
            Some(2),
        )
        .unwrap();
        assert_eq!(images, 2);
        assert_eq!(out[0]["content"][0]["text"], "first");
        assert_eq!(
            out[2],
            obj(r#"{"role":"user","content":[{"type":"image"},{"type":"image"},{"type":"text","text":"describe"}]}"#)
        );
        let mismatch = vision_messages(
            &[r#"{"role":"user","content":[{"type":"image"},{"type":"image"}]}"#.into()],
            Some(1),
        );
        assert!(matches!(mismatch, Err(Error::Unsupported(_))));
    }

    #[test]
    fn tools_go_into_the_vlm_system_message() {
        let tool = obj(r#"{"type":"function","function":{"name":"f","parameters":{}}}"#);
        let (mut msgs, _) = vision_messages(&[r#"{"role":"user","content":"hi"}"#.into()], Some(0)).unwrap();
        tools_into_system(&mut msgs, std::slice::from_ref(&tool));
        let text = msgs[0]["content"][0]["text"].as_str().unwrap();
        assert_eq!(msgs[0]["role"], "system");
        assert!(text.starts_with("# Tools\n\nYou may call"), "{text}");
        assert!(text.contains("<tools>\n{\"function\""), "{text}");
        assert!(text.ends_with("<args-json-object>}\n</tool_call>"), "{text}");
        assert_eq!(msgs[1]["role"], "user");

        let (mut msgs, _) = vision_messages(
            &[
                r#"{"role":"system","content":"Be brief."}"#.into(),
                r#"{"role":"user","content":"hi"}"#.into(),
            ],
            Some(0),
        )
        .unwrap();
        tools_into_system(&mut msgs, &[tool]);
        assert_eq!(msgs.len(), 2);
        let text = msgs[0]["content"][0]["text"].as_str().unwrap();
        assert!(text.starts_with("Be brief.\n\n# Tools\n"), "{text}");
        let before = msgs.clone();
        tools_into_system(&mut msgs, &[]);
        assert_eq!(msgs, before);
    }

    #[test]
    fn tools_must_be_objects() {
        assert_eq!(tools(&[r#"{"name":"f"}"#.into()]).unwrap()[0]["name"], "f");
        assert!(tools(&["[]".into()]).is_err());
    }

    fn run(stops: &[&str], deltas: &[&str]) -> (String, bool) {
        let stops: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
        let mut f = StopFilter::new(&stops);
        let mut out = String::new();
        for d in deltas {
            let (text, hit) = f.push(d);
            out += &text;
            if hit {
                return (out, true);
            }
        }
        out += &f.finish();
        (out, false)
    }

    #[test]
    fn stop_sequences_across_deltas() {
        assert_eq!(run(&[], &["a", "b"]), ("ab".into(), false));
        assert_eq!(run(&["END"], &["foo E", "N", "D bar"]), ("foo ".into(), true));
        assert_eq!(run(&["END"], &["foo EN", "x"]), ("foo ENx".into(), false));
        assert_eq!(run(&["\n\n", "STOP"], &["a\n", "\nb"]), ("a".into(), true));
        assert_eq!(run(&["é!"], &["café", "?"]), ("café?".into(), false));
        assert_eq!(run(&[""], &["x"]), ("x".into(), false));
    }

    #[test]
    fn stop_filter_emits_eagerly() {
        let stops = vec!["<end>".to_string()];
        let mut f = StopFilter::new(&stops);
        assert_eq!(f.push("hello <"), ("hello ".into(), false));
        assert_eq!(f.push("b"), ("<b".into(), false));
    }
}
