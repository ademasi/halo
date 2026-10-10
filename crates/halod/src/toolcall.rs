//! Tool calls: parsing them out of generated text, and tool definitions in the
//! OpenAI and Anthropic shapes converted to the backend's canonical one,
//! `{"type":"function","function":{"name","description","parameters"}}` (what
//! Hugging Face chat templates render).
//!
//! Models write calls as text. Understood: Qwen's `<tool_call>{json}</tool_call>`
//! (the closing tag may be cut off), Llama's `<|python_tag|>{json}`, and a reply
//! that is nothing but `{"name":…,"arguments"|"parameters":…}`. The last two
//! only count when they name a declared tool, so a JSON answer stays text.
//!
//! Small models are sloppy. Seen from Qwen3-VL-2B on the Hailo-10H:
//! `{" name": …, " arguments": {"City": "Bern"}}`, `"args"`, `get Weather`
//! for `get_weather`, single-quoted JSON. Calls are repaired against the
//! declared tools: keys are matched ignoring case, spaces and `_`/`-`, and a
//! body that is not JSON is tried again with `'` read as `"`.

use serde_json::{Map, Value, json};

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";
const PYTHON_TAG: &str = "<|python_tag|>";
const MARKERS: [&str; 2] = [OPEN, PYTHON_TAG];

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// Always a JSON object.
    pub arguments: Value,
}

impl ToolCall {
    fn new(prefix: &str, name: String, arguments: Value) -> Self {
        let id = uuid::Uuid::new_v4().simple().to_string();
        Self {
            id: format!("{prefix}{}", &id[..24]),
            name,
            arguments,
        }
    }

    /// OpenAI `tool_calls[]` entry (`arguments` is a JSON string there).
    pub fn to_openai(&self) -> Value {
        json!({
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments.to_string()},
        })
    }

    /// Anthropic `tool_use` content block.
    pub fn to_anthropic(&self) -> Value {
        json!({"type": "tool_use", "id": self.id, "name": self.name, "input": self.arguments})
    }
}

/// The request's tools: names and parameter names, to repair calls with.
#[derive(Debug, Clone, Default)]
pub struct Declared(Vec<(String, Vec<String>)>);

/// `get Weather`, `get_weather`, `GetWeather` → `getweather`.
fn loose(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

impl Declared {
    /// From canonical tools (`{"type":"function","function":{…}}`).
    pub fn new(tools: &[Value]) -> Self {
        let tools = tools
            .iter()
            .filter_map(|t| {
                let f = &t["function"];
                let name = f["name"].as_str()?.to_owned();
                let params = f["parameters"]["properties"]
                    .as_object()
                    .map(|p| p.keys().cloned().collect())
                    .unwrap_or_default();
                Some((name, params))
            })
            .collect();
        Self(tools)
    }

    fn find(&self, name: &str) -> Option<&(String, Vec<String>)> {
        self.0
            .iter()
            .find(|(n, _)| n == name)
            .or_else(|| self.0.iter().find(|(n, _)| loose(n) == loose(name)))
    }

    /// The declared spelling of `call`'s name and argument names.
    fn repair(&self, mut call: ToolCall) -> ToolCall {
        let Some((name, params)) = self.find(&call.name) else {
            return call;
        };
        call.name = name.clone();
        if let Value::Object(args) = std::mem::take(&mut call.arguments) {
            let args = args.into_iter().map(|(k, v)| {
                let key = params.iter().find(|p| loose(p) == loose(&k)).cloned();
                (key.unwrap_or(k), v)
            });
            call.arguments = Value::Object(args.collect());
        }
        call
    }

    fn knows(&self, name: &str) -> bool {
        self.0.iter().any(|(n, _)| n == name)
    }
}

/// Split generated text into the text to show and the tool calls it makes.
/// Call ids start with `id_prefix` (`call_`, `toolu_`). A call that does not
/// parse stays in the text.
pub fn parse(text: &str, id_prefix: &str, declared: &Declared) -> (String, Vec<ToolCall>) {
    let (visible, calls) = parse_tagged(text, id_prefix);
    let repair = |calls: Vec<ToolCall>| calls.into_iter().map(|c| declared.repair(c)).collect::<Vec<_>>();
    if !calls.is_empty() {
        return (visible, repair(calls));
    }
    let known = |calls: &[ToolCall]| calls.iter().all(|c| declared.knows(&c.name));
    if let Some(i) = text.find(PYTHON_TAG)
        && let Some(calls) = parse_calls(&text[i + PYTHON_TAG.len()..], id_prefix).map(repair)
        && known(&calls)
    {
        return (text[..i].trim_end().to_owned(), calls);
    }
    let bare = text.trim();
    if bare.starts_with('{')
        && let Some(calls) = parse_calls(bare, id_prefix).map(repair)
        && known(&calls)
    {
        return (String::new(), calls);
    }
    (text.to_owned(), Vec::new())
}

/// `<tool_call>…</tool_call>` blocks; the last one may lack its closing tag.
fn parse_tagged(text: &str, id_prefix: &str) -> (String, Vec<ToolCall>) {
    let mut visible = String::new();
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find(OPEN) {
        visible.push_str(&rest[..start]);
        let body_start = start + OPEN.len();
        let (body, next) = match rest[body_start..].find(CLOSE) {
            Some(end) => (&rest[body_start..body_start + end], body_start + end + CLOSE.len()),
            None => (&rest[body_start..], rest.len()),
        };
        // Single-quoted JSON is only tried inside the tags.
        let found = parse_calls(body, id_prefix).or_else(|| parse_calls(&body.replace('\'', "\""), id_prefix));
        match found {
            Some(found) => calls.extend(found),
            None => visible.push_str(&rest[start..next]),
        }
        rest = &rest[next..];
    }
    visible.push_str(rest);
    if calls.is_empty() {
        (text.to_owned(), calls)
    } else {
        (visible.trim().to_owned(), calls)
    }
}

/// One or more JSON call objects, separated by whitespace or `;` (which may
/// also appear inside their strings). None unless all of them are calls.
fn parse_calls(body: &str, id_prefix: &str) -> Option<Vec<ToolCall>> {
    let mut calls = Vec::new();
    let mut rest = body;
    loop {
        rest = rest.trim_start_matches(|c: char| c.is_whitespace() || c == ';');
        if rest.is_empty() {
            break;
        }
        let mut values = serde_json::Deserializer::from_str(rest).into_iter::<Value>();
        let (name, arguments) = call_parts(values.next()?.ok()?)?;
        calls.push(ToolCall::new(id_prefix, name, arguments));
        rest = &rest[values.byte_offset()..];
    }
    (!calls.is_empty()).then_some(calls)
}

/// `{"name", "arguments"|"parameters"|"args"}` (keys matched ignoring
/// case and spaces), possibly wrapped in `{"function":…}`; arguments may be
/// a JSON string.
fn call_parts(v: Value) -> Option<(String, Value)> {
    let Value::Object(obj) = v else { return None };
    let mut obj: Map<String, Value> = obj.into_iter().map(|(k, v)| (k.trim().to_lowercase(), v)).collect();
    if obj.get("function").is_some_and(Value::is_object) {
        return call_parts(obj.remove("function")?);
    }
    let name = obj.get("name")?.as_str()?.trim().to_owned();
    let key = ["arguments", "parameters", "args"]
        .into_iter()
        .find(|k| obj.contains_key(*k))
        .unwrap_or("arguments");
    let args = match obj.remove(key) {
        Some(Value::String(s)) => serde_json::from_str(&s).ok().filter(Value::is_object)?,
        Some(a @ Value::Object(_)) => a,
        None | Some(Value::Null) => Value::Object(Map::new()),
        Some(_) => return None,
    };
    let Value::Object(args) = args else { return None };
    let args = args.into_iter().map(|(k, v)| (k.trim().to_owned(), v)).collect();
    Some((name, Value::Object(args)))
}

/// Streams generated text while holding back anything that may turn into a
/// tool call. Disabled (pure pass-through) when the request has no tools.
#[derive(Debug, Default)]
pub struct ToolStream {
    enabled: bool,
    declared: Declared,
    /// Text not shown yet: a possible marker prefix, or the captured call.
    pending: String,
    capturing: bool,
    shown_any: bool,
}

impl ToolStream {
    pub fn new(enabled: bool, declared: Declared) -> Self {
        Self {
            enabled,
            declared,
            ..Self::default()
        }
    }

    /// Feed a delta; returns the text that is safe to show now.
    pub fn push(&mut self, delta: &str) -> String {
        if !self.enabled {
            return delta.to_owned();
        }
        self.pending.push_str(delta);
        if self.capturing {
            return String::new();
        }
        let head = self.pending.trim_start();
        if !self.shown_any && (head.is_empty() || head.starts_with('{')) {
            // A reply that opens with `{` may be a bare JSON call: keep it all.
            self.capturing = !head.is_empty();
            return String::new();
        }
        if let Some(i) = MARKERS.iter().filter_map(|m| self.pending.find(m)).min() {
            self.capturing = true;
            return self.take(i);
        }
        let keep = MARKERS
            .iter()
            .map(|m| partial_suffix(&self.pending, m))
            .max()
            .unwrap_or(0);
        self.take(self.pending.len() - keep)
    }

    /// End of generation: the rest of the text to show, and the calls.
    pub fn finish(self, id_prefix: &str) -> (String, Vec<ToolCall>) {
        if !self.enabled {
            return (self.pending, Vec::new());
        }
        parse(&self.pending, id_prefix, &self.declared)
    }

    fn take(&mut self, n: usize) -> String {
        let out: String = self.pending.drain(..n).collect();
        self.shown_any |= !out.is_empty();
        out
    }
}

/// Length of the longest suffix of `text` that is a proper prefix of `marker`.
pub fn partial_suffix(text: &str, marker: &str) -> usize {
    (1..marker.len().min(text.len() + 1))
        .rev()
        .find(|&n| text.is_char_boundary(text.len() - n) && marker.starts_with(&text[text.len() - n..]))
        .unwrap_or(0)
}

/// An OpenAI tool (`{"type":"function","function":{…}}`, or the bare
/// function) in canonical form.
pub fn from_openai_tool(tool: &Value) -> Result<Value, String> {
    if let Some(kind) = tool.get("type").and_then(Value::as_str)
        && kind != "function"
    {
        return Err(format!("tool type \"{kind}\" is not supported (only \"function\")"));
    }
    let f = tool.get("function").unwrap_or(tool);
    canonical(f, f.get("parameters"))
}

/// An Anthropic tool (`{"name","description","input_schema"}`) in canonical
/// form. Server tools (web search, bash, …) are refused.
pub fn from_anthropic_tool(tool: &Value) -> Result<Value, String> {
    match tool.get("type").and_then(Value::as_str) {
        None | Some("custom") => canonical(tool, tool.get("input_schema")),
        Some(kind) => Err(format!("tool type \"{kind}\" is not supported (only custom tools)")),
    }
}

fn canonical(f: &Value, schema: Option<&Value>) -> Result<Value, String> {
    let name = f
        .get("name")
        .and_then(Value::as_str)
        .filter(|n| !n.is_empty())
        .ok_or("every tool needs a \"name\"")?;
    let mut function = json!({
        "name": name,
        "parameters": schema.cloned().unwrap_or_else(|| json!({"type": "object", "properties": {}})),
    });
    if let Some(d) = f.get("description").and_then(Value::as_str) {
        function["description"] = d.into();
    }
    Ok(json!({"type": "function", "function": function}))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(calls: &[ToolCall]) -> Vec<(&str, String)> {
        calls
            .iter()
            .map(|c| (c.name.as_str(), c.arguments.to_string()))
            .collect()
    }

    #[test]
    fn qwen_tags() {
        let text = "Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Bern\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"time\", \"arguments\": \"{}\"}\n</tool_call>";
        let (visible, calls) = parse(text, "call_", &Declared::default());
        assert_eq!(visible, "Let me check.");
        assert_eq!(
            names(&calls),
            [("get_weather", r#"{"city":"Bern"}"#.into()), ("time", "{}".into())]
        );
        assert!(calls[0].id.starts_with("call_") && calls[0].id.len() == 29);
        assert_ne!(calls[0].id, calls[1].id);
    }

    #[test]
    fn unterminated_and_broken_calls() {
        let (visible, calls) = parse(
            "<tool_call>\n{\"name\": \"f\", \"arguments\": {}}",
            "c",
            &Declared::default(),
        );
        assert_eq!((visible.as_str(), names(&calls)), ("", vec![("f", "{}".into())]));
        let broken = "<tool_call>{not json</tool_call> ok";
        assert_eq!(parse(broken, "c", &Declared::default()), (broken.to_owned(), vec![]));
    }

    #[test]
    fn semicolons_in_arguments_and_sloppy_calls() {
        let text = "<tool_call>{\"name\": \"bash\", \"arguments\": {\"command\": \"ls; pwd\"}}</tool_call>";
        let (_, calls) = parse(text, "c", &Declared::default());
        assert_eq!(names(&calls), [("bash", r#"{"command":"ls; pwd"}"#.into())]);
        // Qwen3-VL-2B on the 10H, asked for the weather in Bern.
        let text = "<tool_call>\n{\"name\": \"get_weather\", \"args\": {\" city\": \"Bern\"}}\n</tool_call>";
        let (_, calls) = parse(text, "c", &Declared::default());
        assert_eq!(names(&calls), [("get_weather", r#"{"city":"Bern"}"#.into())]);
    }

    #[test]
    fn llama_styles_and_plain_text() {
        let declared = tools(&["a", "b", "g"]);
        let python = "<|python_tag|>{\"name\": \"a\", \"parameters\": {\"x\": 1}}; {\"name\": \"b\"}";
        let (_, calls) = parse(python, "c", &declared);
        assert_eq!(names(&calls), [("a", r#"{"x":1}"#.into()), ("b", "{}".into())]);
        let bare = " {\"type\":\"function\",\"function\":{\"name\":\"g\",\"arguments\":{}}} ";
        let (visible, calls) = parse(bare, "c", &declared);
        assert_eq!((visible.as_str(), names(&calls)), ("", vec![("g", "{}".into())]));
        let json_answer = "{\"answer\": 42}";
        assert_eq!(parse(json_answer, "c", &declared), (json_answer.to_owned(), vec![]));
        assert_eq!(parse("hello", "c", &declared), ("hello".to_owned(), vec![]));
        // JSON that merely has a "name" is an answer, not a call.
        let person = "{\"name\": \"Bob\", \"age\": 3}";
        assert_eq!(parse(person, "c", &declared), (person.to_owned(), vec![]));
        assert_eq!(parse(python, "c", &Declared::default()).1.len(), 0);
    }

    fn tools(names: &[&str]) -> Declared {
        let tools: Vec<Value> = names
            .iter()
            .map(|n| json!({"type": "function", "function": {"name": n, "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}))
            .collect();
        Declared::new(&tools)
    }

    #[test]
    fn sloppy_calls_are_repaired_against_the_declared_tools() {
        let weather = tools(&["get_weather"]);
        // All three seen from Qwen3-VL-2B on the 10H.
        for text in [
            "<tool_call>\n{\"name\":\"get_weather\",\" arguments\":{\"City\":\"Bern\"}}\n</tool_call>",
            "<tool_call>\n{\" name\": \"get Weather\", \" arguments\": { \"City\": \"Bern\" }}\n</tool_call>",
            "<tool_call>\n{'name\": 'get_weather', 'args':{'city':'Bern'}}\n</tool_call>",
        ] {
            let (visible, calls) = parse(text, "c", &weather);
            assert_eq!(visible, "", "{text}");
            assert_eq!(names(&calls), [("get_weather", r#"{"city":"Bern"}"#.into())], "{text}");
        }
        // An unknown argument keeps its name.
        let (_, calls) = parse(
            "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"Day\": 1}}</tool_call>",
            "c",
            &weather,
        );
        assert_eq!(names(&calls), [("get_weather", r#"{"Day":1}"#.into())]);
    }

    fn stream(enabled: bool, deltas: &[&str]) -> (String, String, Vec<ToolCall>) {
        let mut s = ToolStream::new(enabled, tools(&["f", "g"]));
        let shown: String = deltas.iter().map(|d| s.push(d)).collect();
        let (tail, calls) = s.finish("c");
        (shown, tail, calls)
    }

    #[test]
    fn stream_holds_back_calls_and_marker_prefixes() {
        let (shown, tail, calls) = stream(
            true,
            &[
                "Sure",
                " thing <",
                "tool",
                "_call>\n{\"name\": ",
                "\"f\", \"arguments\": {}}\n</tool_call>",
            ],
        );
        assert_eq!((shown.as_str(), tail.as_str()), ("Sure thing ", ""));
        assert_eq!(names(&calls), [("f", "{}".into())]);

        let (shown, tail, calls) = stream(true, &["a <", "b> c"]);
        assert_eq!((shown + &tail, calls.len()), ("a <b> c".to_owned(), 0));

        let (shown, tail, calls) = stream(true, &[" ", "{\"name\": \"g\"}"]);
        assert_eq!((shown.as_str(), tail.as_str(), calls.len()), ("", "", 1));

        let (shown, tail, _) = stream(true, &["{\"answer\"", ": 1}"]);
        assert_eq!((shown.as_str(), tail.as_str()), ("", "{\"answer\": 1}"));

        let (shown, tail, calls) = stream(false, &["<tool_call>{\"name\": \"f\"}</tool_call>"]);
        assert_eq!(
            (shown.as_str(), tail.as_str(), calls.len()),
            ("<tool_call>{\"name\": \"f\"}</tool_call>", "", 0)
        );
    }

    #[test]
    fn partial_suffixes() {
        assert_eq!(partial_suffix("abc <tool_c", OPEN), 7);
        assert_eq!(partial_suffix("abc <", OPEN), 1);
        assert_eq!(partial_suffix("abc", OPEN), 0);
        assert_eq!(partial_suffix("é<", OPEN), 1);
    }

    #[test]
    fn tool_definitions() {
        let openai = json!({"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}});
        let anthropic = json!({"name": "f", "description": "d", "input_schema": {"type": "object"}});
        assert_eq!(
            from_openai_tool(&openai).unwrap(),
            from_anthropic_tool(&anthropic).unwrap()
        );
        let bare = from_anthropic_tool(&json!({"name": "g"})).unwrap();
        assert_eq!(bare["function"]["parameters"]["type"], "object");
        assert!(from_anthropic_tool(&json!({"type": "web_search_20250305", "name": "web_search"})).is_err());
        assert!(from_openai_tool(&json!({"type": "function", "function": {}})).is_err());
    }

    #[test]
    fn api_shapes() {
        let c = ToolCall::new("toolu_", "f".into(), json!({"a": 1}));
        assert_eq!(c.to_openai()["function"]["arguments"], "{\"a\":1}");
        assert_eq!(c.to_anthropic()["input"]["a"], 1);
    }
}
