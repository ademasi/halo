//! OpenAI-compatible chat and model listing, plus Ollama `/api/ps`.
//!
//! `POST /v1/chat/completions` returns `chat.completion`, or with `stream`
//! `chat.completion.chunk` SSE events ending in `data: [DONE]` (and a usage
//! chunk first with `stream_options.include_usage`). Tool calls parsed from
//! the model's text come back as `tool_calls` with `finish_reason:"tool_calls"`.
//! With `reasoning_effort` set, a `<think>` block comes back as
//! `reasoning_content` (as DeepSeek and vLLM do); otherwise it is dropped.

use std::convert::Infallible;
use std::time::{Duration, SystemTime};

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use futures::Stream;
use halo_proto::{ModelInfo, ModelKind, ModelState};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{Peer, error};
use crate::chat::{self, Failure, Generation, Outcome, ReplyOpts, Step, gen_params, parse_body, unix_now};
use crate::manager::DEFAULT_CONTEXT;
use crate::state::AppState;
use crate::toolcall::{self, ToolCall};

pub fn router() -> Router<AppState> {
    Router::new()
        .route("/v1/models", get(models))
        .route("/v1/models/{id}", get(model))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/api/ps", get(ps))
}

fn model_json(m: &ModelInfo) -> Value {
    json!({
        "id": m.id,
        "object": "model",
        "created": 0,
        "owned_by": "halo",
        "kind": m.kind,
        "state": m.state.name(),
        "context_length": m.context_length,
        "aliases": m.aliases,
    })
}

async fn models(State(state): State<AppState>) -> Json<Value> {
    let data: Vec<Value> = state.manager.models().iter().map(model_json).collect();
    Json(json!({"object": "list", "data": data}))
}

async fn model(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    let models = state.manager.models();
    match models.iter().find(|m| m.id == id || m.aliases.contains(&id)) {
        Some(m) => Json(model_json(m)).into_response(),
        None => error(
            StatusCode::NOT_FOUND,
            "not_found_error",
            format!("unknown model \"{id}\""),
        ),
    }
}

/// Ollama's running-models list, as flm-transcribe reads it to pick the chat
/// model: the default chat model first (halod loads it on demand, so it
/// counts as available once downloaded), then the other loaded llm/vlm models.
async fn ps(State(state): State<AppState>) -> Json<Value> {
    let models = state.manager.models();
    let default = state.manager.default_for(ModelKind::Llm);
    let available = |m: &&ModelInfo| !matches!(m.state, ModelState::Absent | ModelState::Downloading { .. });
    let first = models
        .iter()
        .filter(|m| Some(&m.id) == default.as_ref())
        .find(available);
    let loaded = models
        .iter()
        .filter(|m| m.kind.is_generative() && m.state.is_loaded() && Some(&m.id) != default.as_ref());
    let idle_s = state.cfg.genai_idle_recycle_s;
    let list: Vec<Value> = first.into_iter().chain(loaded).map(|m| ps_json(m, idle_s)).collect();
    Json(json!({"models": list}))
}

fn ps_json(m: &ModelInfo, idle_s: u64) -> Value {
    let size = m.device_mb * 1024 * 1024;
    let since = m
        .last_used
        .map_or_else(SystemTime::now, |ms| SystemTime::UNIX_EPOCH + Duration::from_millis(ms));
    // A pinned model never expires; Ollama shows a date far ahead for that.
    let keep = Duration::from_secs(if m.pinned { 100 * 365 * 86_400 } else { idle_s });
    json!({
        "name": m.id,
        "model": m.id,
        "size": size,
        "digest": "",
        "details": {
            "parent_model": "",
            "format": "hef",
            "family": m.kind,
            "families": [m.kind],
            "parameter_size": "",
            "quantization_level": "",
        },
        "expires_at": humantime::format_rfc3339_seconds(since + keep).to_string(),
        "size_vram": size,
        "context_length": m.context_length,
    })
}

#[derive(Debug, Deserialize)]
struct ChatRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<Value>,
    stream: Option<bool>,
    stream_options: Option<Value>,
    max_tokens: Option<u32>,
    max_completion_tokens: Option<u32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    seed: Option<i64>,
    stop: Option<Value>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    n: Option<u32>,
    /// Any value but `"none"` asks for the model's reasoning, if it has any.
    reasoning_effort: Option<Value>,
}

async fn chat_completions(State(state): State<AppState>, Peer(peer): Peer, body: Bytes) -> Response {
    chat(state, peer, &body).await.unwrap_or_else(|f| f.openai())
}

async fn chat(state: AppState, peer: String, body: &[u8]) -> Result<Response, Failure> {
    let req: ChatRequest = parse_body(body)?;
    if req.n.unwrap_or(1) > 1 {
        return Err(Failure::bad_request("n > 1 is not supported"));
    }
    let tools = match req.tool_choice.as_ref().and_then(Value::as_str) {
        Some("none") => Vec::new(),
        _ => req
            .tools
            .iter()
            .flatten()
            .map(toolcall::from_openai_tool)
            .collect::<Result<_, _>>()
            .map_err(Failure::bad_request)?,
    };
    let mut prompt = chat::from_openai(&req.messages, tools).map_err(Failure::bad_request)?;
    if prompt.messages.is_empty() {
        return Err(Failure::bad_request("messages must not be empty"));
    }
    prompt.default_system(&state.cfg.default_system_prompt);
    let manager = &state.manager;
    let model = manager.resolve(req.model.as_deref().unwrap_or(""), !prompt.frames.is_empty())?;
    let context = manager.max_context(&model).unwrap_or(DEFAULT_CONTEXT);
    let params = gen_params(
        req.max_completion_tokens.or(req.max_tokens),
        context,
        req.temperature,
        req.top_p,
        req.top_k,
        req.seed,
    );
    let opts = ReplyOpts {
        stops: stop_list(req.stop)?,
        thinking: req
            .reasoning_effort
            .as_ref()
            .is_some_and(|e| !e.is_null() && e != "none"),
        id_prefix: "call_",
    };
    let reply = Generation::start(manager.clone(), &model, prompt, params, opts, peer).await?;
    let id = format!("chatcmpl-{}", reply.id.trim_start_matches("req_"));
    let request_id = [("x-request-id", reply.id.clone())];
    if req.stream.unwrap_or(false) {
        let usage = req.stream_options.as_ref().is_some_and(|o| o["include_usage"] == true);
        let sse = Sse::new(chunks(reply, id, model, usage)).keep_alive(KeepAlive::default());
        return Ok((request_id, sse).into_response());
    }
    let outcome = reply.collect().await?;
    Ok((request_id, Json(completion(&id, &model, &outcome))).into_response())
}

/// `stop`: a string or a list of up to 4 strings.
fn stop_list(stop: Option<Value>) -> Result<Vec<String>, Failure> {
    match stop {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(vec![s]),
        Some(Value::Array(items)) => items
            .into_iter()
            .map(|v| match v {
                Value::String(s) => Ok(s),
                _ => Err(Failure::bad_request("stop must be a string or a list of strings")),
            })
            .collect(),
        Some(_) => Err(Failure::bad_request("stop must be a string or a list of strings")),
    }
}

fn usage(o: &Outcome) -> Value {
    json!({
        "prompt_tokens": o.prompt_tokens,
        "completion_tokens": o.completion_tokens,
        "total_tokens": o.prompt_tokens + o.completion_tokens,
    })
}

fn completion(id: &str, model: &str, o: &Outcome) -> Value {
    let content = if o.text.is_empty() && !o.tool_calls.is_empty() {
        Value::Null
    } else {
        o.text.clone().into()
    };
    let mut message = json!({"role": "assistant", "content": content, "refusal": null});
    if !o.thinking.is_empty() {
        message["reasoning_content"] = o.thinking.clone().into();
    }
    if !o.tool_calls.is_empty() {
        message["tool_calls"] = o.tool_calls.iter().map(ToolCall::to_openai).collect();
    }
    json!({
        "id": id,
        "object": "chat.completion",
        "created": unix_now(),
        "model": model,
        "choices": [{"index": 0, "message": message, "logprobs": null, "finish_reason": o.stop.openai()}],
        "usage": usage(o),
        "system_fingerprint": null,
    })
}

/// `chat.completion.chunk` events, then the usage chunk (if asked) and `[DONE]`.
fn chunks(
    mut reply: Generation,
    id: String,
    model: String,
    include_usage: bool,
) -> impl Stream<Item = Result<SseEvent, Infallible>> {
    let created = unix_now();
    let chunk = move |choices: Value, usage: Option<Value>| {
        let mut v = json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "system_fingerprint": null,
            "choices": choices,
        });
        if include_usage {
            v["usage"] = usage.unwrap_or(Value::Null);
        }
        Ok(SseEvent::default().data(v.to_string()))
    };
    let delta = |delta: Value, finish: Option<&str>| json!([{"index": 0, "delta": delta, "logprobs": null, "finish_reason": finish}]);
    async_stream::stream! {
        yield chunk(delta(json!({"role": "assistant", "content": ""}), None), None);
        loop {
            match reply.next().await {
                Ok(Some(Step::Thinking(text))) => yield chunk(delta(json!({"reasoning_content": text}), None), None),
                Ok(Some(Step::Text(text))) => yield chunk(delta(json!({"content": text}), None), None),
                Ok(Some(Step::Done(o))) => {
                    if !o.thinking.is_empty() {
                        yield chunk(delta(json!({"reasoning_content": o.thinking}), None), None);
                    }
                    if !o.text.is_empty() {
                        yield chunk(delta(json!({"content": o.text}), None), None);
                    }
                    if !o.tool_calls.is_empty() {
                        let calls: Vec<Value> = o
                            .tool_calls
                            .iter()
                            .enumerate()
                            .map(|(i, c)| {
                                let mut v = c.to_openai();
                                v["index"] = i.into();
                                v
                            })
                            .collect();
                        yield chunk(delta(json!({"tool_calls": calls}), None), None);
                    }
                    yield chunk(delta(json!({}), Some(o.stop.openai())), None);
                    if include_usage {
                        yield chunk(json!([]), Some(usage(&o)));
                    }
                    yield Ok(SseEvent::default().data("[DONE]"));
                    break;
                }
                Ok(None) => break,
                Err(f) => {
                    yield Ok(SseEvent::default().data(f.openai_json().to_string()));
                    break;
                }
            }
        }
    }
}
