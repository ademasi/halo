//! Anthropic Messages API: `POST /v1/messages` (plain or streamed) and
//! `POST /v1/messages/count_tokens`. `anthropic-version` and `anthropic-beta`
//! headers are accepted and ignored; every answer carries a `request-id`.
//!
//! Streams follow the API's event order: `message_start`, `ping`, per content
//! block `content_block_start` / `content_block_delta` (`text_delta`, or one
//! `input_json_delta` with a tool call's whole input) / `content_block_stop`,
//! then `message_delta` (stop reason and usage) and `message_stop`. Input
//! tokens are only known once the model is done, so `message_start` reports 0
//! and `message_delta` the real count.
//!
//! `thinking` (`{"type":"enabled"|"adaptive",…}`) is accepted; a `<think>`
//! block the model writes then comes back as a `thinking` content block
//! (`thinking_delta` events, empty `signature`), otherwise it is dropped.
//! Qwen3-VL-2B-Instruct does not think, so it answers without one.

use std::convert::Infallible;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use bytes::Bytes;
use futures::Stream;
use serde::Deserialize;
use serde_json::{Value, json};

use super::Peer;
use crate::chat::{self, Failure, Generation, Outcome, Prompt, ReplyOpts, Step, gen_params, parse_body};
use crate::manager::{DEFAULT_CONTEXT, Job, JobOutput};
use crate::state::AppState;
use crate::toolcall::{self, ToolCall};

pub fn router() -> Router<AppState> {
    Router::new()
        .route("/v1/messages", post(messages))
        .route("/v1/messages/count_tokens", post(count_tokens))
}

#[derive(Debug, Deserialize)]
struct MessagesRequest {
    #[serde(default)]
    model: String,
    max_tokens: Option<u32>,
    messages: Vec<Value>,
    system: Option<Value>,
    stop_sequences: Option<Vec<String>>,
    stream: Option<bool>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    thinking: Option<Value>,
}

impl MessagesRequest {
    fn prompt(&self) -> Result<Prompt, Failure> {
        let tools = match self.tool_choice.as_ref().map(|c| &c["type"]) {
            Some(t) if t == "none" => Vec::new(),
            _ => self
                .tools
                .iter()
                .flatten()
                .map(toolcall::from_anthropic_tool)
                .collect::<Result<_, _>>()
                .map_err(Failure::bad_request)?,
        };
        let prompt = chat::from_anthropic(self.system.as_ref(), &self.messages, tools).map_err(Failure::bad_request)?;
        if self.messages.is_empty() {
            return Err(Failure::bad_request("messages: at least one message is required"));
        }
        Ok(prompt)
    }
}

async fn messages(State(state): State<AppState>, Peer(peer): Peer, body: Bytes) -> Response {
    create(state, peer, &body).await.unwrap_or_else(|f| f.anthropic())
}

async fn create(state: AppState, peer: String, body: &[u8]) -> Result<Response, Failure> {
    let req: MessagesRequest = parse_body(body)?;
    let max_tokens = req
        .max_tokens
        .ok_or_else(|| Failure::bad_request("max_tokens: Field required"))?;
    let mut prompt = req.prompt()?;
    prompt.default_system(&state.cfg.default_system_prompt);
    let manager = &state.manager;
    let model = manager.resolve(&req.model, !prompt.frames.is_empty())?;
    let context = manager.max_context(&model).unwrap_or(DEFAULT_CONTEXT);
    let params = gen_params(Some(max_tokens), context, req.temperature, req.top_p, req.top_k, None);
    let thinking = req
        .thinking
        .as_ref()
        .and_then(|t| t["type"].as_str())
        .is_some_and(|t| t != "disabled");
    let opts = ReplyOpts {
        stops: req.stop_sequences.unwrap_or_default(),
        thinking,
        id_prefix: "toolu_",
    };
    let reply = Generation::start(manager.clone(), &model, prompt, params, opts, peer).await?;
    let id = format!("msg_{}", reply.id.trim_start_matches("req_"));
    let request_id = [("request-id", reply.id.clone())];
    if req.stream.unwrap_or(false) {
        let sse = Sse::new(events(reply, id, model)).keep_alive(KeepAlive::default());
        return Ok((request_id, sse).into_response());
    }
    let outcome = reply.collect().await?;
    Ok((request_id, Json(message(&id, &model, &outcome))).into_response())
}

async fn count_tokens(State(state): State<AppState>, Peer(peer): Peer, body: Bytes) -> Response {
    count(state, peer, &body).await.unwrap_or_else(|f| f.anthropic())
}

async fn count(state: AppState, peer: String, body: &[u8]) -> Result<Response, Failure> {
    let req: MessagesRequest = parse_body(body)?;
    let mut prompt = req.prompt()?;
    prompt.default_system(&state.cfg.default_system_prompt);
    let model = state.manager.resolve(&req.model, !prompt.frames.is_empty())?;
    let messages = prompt.messages.iter().map(Value::to_string).collect();
    let tools = prompt.tools.iter().map(Value::to_string).collect();
    let handle = state
        .manager
        .submit(&model, Job::CountTokens { messages, tools }, peer)
        .await?;
    match handle.finish().await? {
        JobOutput::Tokens(n) => Ok(Json(json!({"input_tokens": n})).into_response()),
        _ => Err(Failure::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "the model answered with something else",
        )),
    }
}

fn usage(input: u32, output: u32) -> Value {
    json!({
        "input_tokens": input,
        "output_tokens": output,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    })
}

fn message(id: &str, model: &str, o: &Outcome) -> Value {
    let mut content = Vec::new();
    if !o.thinking.is_empty() {
        content.push(json!({"type": "thinking", "thinking": o.thinking, "signature": ""}));
    }
    if !o.text.is_empty() || o.tool_calls.is_empty() {
        content.push(json!({"type": "text", "text": o.text}));
    }
    content.extend(o.tool_calls.iter().map(ToolCall::to_anthropic));
    json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": o.stop.anthropic(),
        "stop_sequence": o.stop.stop_sequence(),
        "usage": usage(o.prompt_tokens, o.completion_tokens),
    })
}

fn event(data: Value) -> Result<SseEvent, Infallible> {
    let name = data["type"].as_str().unwrap_or("error").to_owned();
    Ok(SseEvent::default().event(name).data(data.to_string()))
}

/// Content blocks of a streamed message, started and stopped in order.
#[derive(Default)]
struct Blocks {
    started: usize,
    open: Option<&'static str>,
    text_seen: bool,
}

impl Blocks {
    /// Events that make a `kind` ("thinking" or "text") block the open one.
    fn switch(&mut self, kind: &'static str) -> Vec<Value> {
        if self.open == Some(kind) {
            return Vec::new();
        }
        let mut out = self.stop();
        let block = match kind {
            "thinking" => json!({"type": "thinking", "thinking": "", "signature": ""}),
            _ => json!({"type": "text", "text": ""}),
        };
        out.push(json!({"type": "content_block_start", "index": self.started, "content_block": block}));
        self.started += 1;
        self.open = Some(kind);
        self.text_seen |= kind == "text";
        out
    }

    /// Text for the open block.
    fn delta(&self, text: String) -> Value {
        let delta = match self.open {
            Some("thinking") => json!({"type": "thinking_delta", "thinking": text}),
            _ => json!({"type": "text_delta", "text": text}),
        };
        json!({"type": "content_block_delta", "index": self.started - 1, "delta": delta})
    }

    fn stop(&mut self) -> Vec<Value> {
        match self.open.take() {
            Some(_) => vec![json!({"type": "content_block_stop", "index": self.started - 1})],
            None => Vec::new(),
        }
    }

    /// A whole tool_use block: start (empty input), the input as one
    /// `input_json_delta`, stop.
    fn tool_use(&mut self, call: &ToolCall) -> Vec<Value> {
        let index = self.started;
        self.started += 1;
        let mut block = call.to_anthropic();
        block["input"] = json!({});
        let partial = call.arguments.to_string();
        vec![
            json!({"type": "content_block_start", "index": index, "content_block": block}),
            json!({"type": "content_block_delta", "index": index, "delta": {"type": "input_json_delta", "partial_json": partial}}),
            json!({"type": "content_block_stop", "index": index}),
        ]
    }
}

fn events(mut reply: Generation, id: String, model: String) -> impl Stream<Item = Result<SseEvent, Infallible>> {
    async_stream::stream! {
        let mut start = message(&id, &model, &Outcome {
            text: String::new(),
            thinking: String::new(),
            tool_calls: Vec::new(),
            stop: chat::StopReason::EndTurn,
            prompt_tokens: 0,
            completion_tokens: 0,
        });
        start["content"] = json!([]);
        start["stop_reason"] = Value::Null;
        yield event(json!({"type": "message_start", "message": start}));
        yield event(json!({"type": "ping"}));
        let mut blocks = Blocks::default();
        loop {
            match reply.next().await {
                Ok(Some(Step::Thinking(text))) => {
                    for e in blocks.switch("thinking") {
                        yield event(e);
                    }
                    yield event(blocks.delta(text));
                }
                Ok(Some(Step::Text(text))) => {
                    for e in blocks.switch("text") {
                        yield event(e);
                    }
                    yield event(blocks.delta(text));
                }
                Ok(Some(Step::Done(o))) => {
                    if !o.thinking.is_empty() {
                        for e in blocks.switch("thinking") {
                            yield event(e);
                        }
                        yield event(blocks.delta(o.thinking.clone()));
                    }
                    // Like the plain answer: a text block unless the reply
                    // is nothing but tool calls.
                    if !o.text.is_empty() || (o.tool_calls.is_empty() && !blocks.text_seen) {
                        for e in blocks.switch("text") {
                            yield event(e);
                        }
                    }
                    if !o.text.is_empty() {
                        yield event(blocks.delta(o.text.clone()));
                    }
                    for e in blocks.stop() {
                        yield event(e);
                    }
                    for call in &o.tool_calls {
                        for e in blocks.tool_use(call) {
                            yield event(e);
                        }
                    }
                    yield event(json!({
                        "type": "message_delta",
                        "delta": {"stop_reason": o.stop.anthropic(), "stop_sequence": o.stop.stop_sequence()},
                        "usage": usage(o.prompt_tokens, o.completion_tokens),
                    }));
                    yield event(json!({"type": "message_stop"}));
                    break;
                }
                Ok(None) => break,
                Err(f) => {
                    yield event(f.anthropic_json());
                    break;
                }
            }
        }
    }
}
