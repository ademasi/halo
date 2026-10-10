//! OpenAI/flm-transcribe-compatible transcription:
//! `POST /v1/audio/transcriptions` and `POST /v1/audio/translations`.
//!
//! Multipart fields: `file` (required), `model`, `language`, `response_format`
//! (json | text | verbose_json | srt | vtt) and `stream`. Any `model` that is
//! not a catalog asr model or alias (`whisper-1`, `whisper-v3`, …) gets the
//! default asr model. With `stream=true` the answer is SSE: one `data:` event
//! per segment as it is decoded ([`TranscriptionSegment`] fields plus OpenAI's
//! `type`/`delta`, so the openai SDK can iterate it too), then `data: [DONE]`;
//! a failure is a single `data: {"error":…}` event. Keep-alive comments flow
//! while the request waits in the queue.

use std::convert::Infallible;

use axum::Json;
use axum::Router;
use axum::extract::multipart::MultipartRejection;
use axum::extract::{Multipart, State};
use axum::http::{StatusCode, header};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use bytes::Bytes;
use futures::Stream;
use halo_hailo::AsrOptions;
use halo_proto::{
    ModelKind, Segment, Transcription, TranscriptionSegment, TranscriptionVerbose, join_text, to_srt, to_vtt,
};
use serde_json::json;

use super::Peer;
use crate::audio_decode::{self, DecodeError, SAMPLE_RATE};
use crate::chat::Failure;
use crate::manager::{Job, JobEvent, JobHandle, JobOutput};
use crate::state::AppState;

pub fn router() -> Router<AppState> {
    Router::new()
        .route("/v1/audio/transcriptions", post(transcriptions))
        .route("/v1/audio/translations", post(translations))
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Format {
    Json,
    Text,
    Verbose,
    Srt,
    Vtt,
}

impl Format {
    fn parse(s: &str) -> Result<Self, Failure> {
        Ok(match s {
            "" | "json" => Self::Json,
            "text" => Self::Text,
            "verbose_json" => Self::Verbose,
            "srt" => Self::Srt,
            "vtt" => Self::Vtt,
            other => {
                return Err(Failure::bad_request(format!(
                    "response_format \"{other}\" is not one of json, text, verbose_json, srt, vtt"
                )));
            }
        })
    }
}

struct Upload {
    file: Bytes,
    model: String,
    language: Option<String>,
    format: Format,
    stream: bool,
}

async fn transcriptions(
    State(state): State<AppState>,
    Peer(peer): Peer,
    form: Result<Multipart, MultipartRejection>,
) -> Response {
    run(state, peer, form, false).await.unwrap_or_else(|f| f.openai())
}

async fn translations(
    State(state): State<AppState>,
    Peer(peer): Peer,
    form: Result<Multipart, MultipartRejection>,
) -> Response {
    run(state, peer, form, true).await.unwrap_or_else(|f| f.openai())
}

async fn run(
    state: AppState,
    peer: String,
    form: Result<Multipart, MultipartRejection>,
    translate: bool,
) -> Result<Response, Failure> {
    let form = form.map_err(|e| Failure::new(e.status(), e.body_text()))?;
    let up = read_form(form).await?;
    let model = asr_model(&state, &up.model)?;
    let file = up.file;
    let pcm = tokio::task::spawn_blocking(move || audio_decode::decode(&file))
        .await
        .map_err(|e| Failure::new(StatusCode::INTERNAL_SERVER_ERROR, format!("audio decoder crashed: {e}")))?
        .map_err(decode_failure)?;
    if pcm.is_empty() {
        return Err(Failure::bad_request("the audio file has no samples"));
    }
    let duration = pcm.len() as f32 / SAMPLE_RATE as f32;
    let opts = AsrOptions {
        language: up.language.clone(),
        translate,
    };
    let handle = state.manager.submit(&model, Job::Asr { pcm, opts }, peer).await?;
    let request_id = [("x-request-id", handle.id.clone())];
    if up.stream {
        let sse = Sse::new(segment_events(handle)).keep_alive(KeepAlive::default());
        return Ok((request_id, sse).into_response());
    }
    let JobOutput::Asr(segments) = handle.finish().await? else {
        return Err(Failure::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "the model answered with something else",
        ));
    };
    let task = if translate { "translate" } else { "transcribe" };
    let language = up.language.as_deref().unwrap_or("auto");
    Ok((request_id, render(up.format, task, language, duration, &segments)).into_response())
}

async fn read_form(mut form: Multipart) -> Result<Upload, Failure> {
    let bad = |e: axum::extract::multipart::MultipartError| Failure::new(e.status(), e.body_text());
    let mut up = Upload {
        file: Bytes::new(),
        model: String::new(),
        language: None,
        format: Format::Json,
        stream: false,
    };
    let mut has_file = false;
    while let Some(field) = form.next_field().await.map_err(bad)? {
        let name = field.name().unwrap_or("").to_owned();
        if name == "file" {
            up.file = field.bytes().await.map_err(bad)?;
            has_file = true;
            continue;
        }
        let value = field.text().await.map_err(bad)?;
        let value = value.trim();
        match name.as_str() {
            "model" => up.model = value.into(),
            "language" => {
                up.language = Some(value.to_ascii_lowercase()).filter(|l| !l.is_empty() && l != "auto");
            }
            "response_format" => up.format = Format::parse(value)?,
            "stream" => up.stream = matches!(value, "true" | "True" | "1"),
            _ => {}
        }
    }
    if !has_file {
        return Err(Failure::bad_request("missing the \"file\" field"));
    }
    Ok(up)
}

/// The catalog asr model named (by id or alias), or the default one for any
/// other name; naming a model of another kind is an error.
fn asr_model(state: &AppState, requested: &str) -> Result<String, Failure> {
    let models = state.manager.models();
    let named = models
        .iter()
        .find(|m| m.id == requested || m.aliases.iter().any(|a| a == requested));
    match named {
        Some(m) if m.kind == ModelKind::Asr => Ok(m.id.clone()),
        Some(m) => Err(Failure::bad_request(format!(
            "model {} is a {} model, not a transcription model",
            m.id, m.kind
        ))),
        None => state
            .manager
            .default_for(ModelKind::Asr)
            .ok_or_else(|| Failure::new(StatusCode::NOT_FOUND, "no transcription model in the catalog")),
    }
}

fn decode_failure(e: DecodeError) -> Failure {
    let status = match e {
        DecodeError::Unsupported(_) => StatusCode::UNSUPPORTED_MEDIA_TYPE,
        DecodeError::Invalid(_) => StatusCode::BAD_REQUEST,
    };
    Failure::new(status, e.to_string())
}

fn render(format: Format, task: &str, language: &str, duration: f32, segments: &[Segment]) -> Response {
    let text =
        |content_type: &'static str, body: String| ([(header::CONTENT_TYPE, content_type)], body).into_response();
    match format {
        Format::Json => Json(Transcription {
            text: join_text(segments),
        })
        .into_response(),
        Format::Verbose => Json(TranscriptionVerbose::new(task, language, duration, segments)).into_response(),
        Format::Text => text("text/plain; charset=utf-8", join_text(segments) + "\n"),
        Format::Srt => text("text/plain; charset=utf-8", to_srt(segments)),
        Format::Vtt => text("text/vtt; charset=utf-8", to_vtt(segments)),
    }
}

/// One SSE event per segment, then `[DONE]`; or one error event.
fn segment_events(mut handle: JobHandle) -> impl Stream<Item = Result<SseEvent, Infallible>> {
    async_stream::stream! {
        let mut id = 0;
        loop {
            match handle.events.recv().await {
                Some(JobEvent::Segment(seg)) => {
                    yield Ok(segment_event(id, &seg));
                    id += 1;
                }
                Some(JobEvent::Done(_)) => {
                    yield Ok(SseEvent::default().data("[DONE]"));
                    break;
                }
                Some(JobEvent::Failed(e)) => {
                    yield Ok(SseEvent::default().data(Failure::from(e).openai_json().to_string()));
                    break;
                }
                Some(_) => {}
                None => {
                    let gone = Failure::new(StatusCode::INTERNAL_SERVER_ERROR, "model thread stopped without an answer");
                    yield Ok(SseEvent::default().data(gone.openai_json().to_string()));
                    break;
                }
            }
        }
    }
}

fn segment_event(id: u32, seg: &Segment) -> SseEvent {
    let mut v = serde_json::to_value(TranscriptionSegment::new(id, seg)).expect("segments serialize");
    v["type"] = json!("transcript.text.delta");
    v["delta"] = json!(seg.text);
    SseEvent::default().data(v.to_string())
}
