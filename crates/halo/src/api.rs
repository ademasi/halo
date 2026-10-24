//! Typed wrapper over halod's HTTP API.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use anyhow::{Context, anyhow, bail};
use futures::StreamExt;
use futures::stream::BoxStream;
use halo_proto::{
    ActionResponse, DetectResponse, Event, PoseResponse, Segment, Status, TranscriptionResponse, VisionRequest,
};
use reqwest::multipart::{Form, Part};
use reqwest::{Body, Method, Request, RequestBuilder, Response, Url};
use serde::de::DeserializeOwned;
use serde_json::Value;
use tokio::io::AsyncReadExt;

use crate::servers::{Servers, Timing};
use crate::sse;

/// Quick control calls; streams and model loads have no overall timeout.
const SHORT_TIMEOUT: Duration = Duration::from_secs(15);
/// How long a replayable request keeps retrying a refused connection by
/// default: halod restarting to free the chip is gone for ~3 s.
const RECONNECT_FOR: Duration = Duration::from_secs(5);

#[derive(Clone)]
pub struct Client {
    /// Shared by every clone, so a switch to another server is seen by all.
    servers: Arc<Servers>,
    token: Option<String>,
    http: reqwest::Client,
    reconnect_for: Duration,
}

/// One chunk of a streamed chat completion.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChatChunk {
    pub text: String,
    pub finish: Option<String>,
    pub usage: Option<Usage>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
}

/// A 16 kHz mono WAV to transcribe. `sent` counts the bytes read for upload.
pub struct Upload<'a> {
    pub wav: &'a Path,
    pub file_name: String,
    pub model: String,
    pub language: Option<String>,
    pub sent: Arc<AtomicU64>,
}

impl Client {
    pub fn new(base: &str, token: Option<String>) -> anyhow::Result<Self> {
        Self::with_servers(vec![base.to_owned()], token)
    }

    /// Several base URLs of the same halod, in priority order. The first is
    /// in use until [`pick`](Self::pick).
    pub fn with_servers(urls: Vec<String>, token: Option<String>) -> anyhow::Result<Self> {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .build()?;
        Ok(Self {
            servers: Arc::new(Servers::new(urls, Timing::default())),
            token,
            http,
            reconnect_for: RECONNECT_FOR,
        })
    }

    /// Use the first server that answers (see [`crate::servers::best`]);
    /// free with a single one.
    pub async fn pick(&self) {
        self.servers.pick(&self.http).await;
    }

    /// How long a refused connection is retried (0: fail at once).
    pub fn reconnect_for(mut self, d: Duration) -> Self {
        self.reconnect_for = d;
        self
    }

    /// The server in use.
    pub fn base(&self) -> &str {
        self.servers.base()
    }

    /// `hailo-host:8840`: the base without its scheme.
    pub fn host(&self) -> &str {
        let base = self.base();
        base.split_once("://").map_or(base, |(_, h)| h)
    }

    /// A request to `path` (starting with `/`) with the token attached.
    pub fn request(&self, method: Method, path: &str) -> RequestBuilder {
        let req = self.http.request(method, format!("{}{path}", self.base()));
        match &self.token {
            Some(t) => req.bearer_auth(t),
            None => req,
        }
    }

    pub async fn status(&self) -> anyhow::Result<Status> {
        let req = self.request(Method::GET, "/halo/status").timeout(SHORT_TIMEOUT);
        json(self.send(req).await?).await
    }

    /// One `/halo/status` attempt, no retries: for polling while halod may
    /// be restarting.
    pub async fn status_once(&self) -> anyhow::Result<Status> {
        let server = self.servers.current();
        let req = self
            .request(Method::GET, "/halo/status")
            .timeout(Duration::from_secs(5));
        json(req.send().await.map_err(|e| self.send_error(e, server, false))?).await
    }

    /// `action` is load, unload or pull. Returns when the server is done.
    pub async fn model_action(&self, id: &str, action: &str) -> anyhow::Result<ActionResponse> {
        let req = self.request(Method::POST, &format!("/halo/models/{id}/{action}"));
        json(self.send(req).await?).await
    }

    pub async fn abort(&self, request_id: &str) -> anyhow::Result<ActionResponse> {
        let req = self
            .request(Method::POST, &format!("/halo/requests/{request_id}/abort"))
            .timeout(SHORT_TIMEOUT);
        json(self.send(req).await?).await
    }

    /// `GET /halo/events`: a status snapshot first, then live events.
    /// Events this client does not know are skipped.
    pub async fn events(&self) -> anyhow::Result<BoxStream<'static, anyhow::Result<Event>>> {
        let req = self
            .request(Method::GET, "/halo/events")
            .header("accept", "text/event-stream");
        let resp = check(self.send(req).await?).await?;
        Ok(sse::messages(resp)
            .filter_map(|m| async move {
                match m {
                    Ok(m) => Event::from_sse(&m.event, &m.data).ok().map(Ok),
                    Err(e) => Some(Err(anyhow!(e).context("event stream broke"))),
                }
            })
            .boxed())
    }

    /// `POST /v1/chat/completions` with `stream: true` set on `body`.
    pub async fn chat_stream(&self, mut body: Value) -> anyhow::Result<BoxStream<'static, anyhow::Result<ChatChunk>>> {
        body["stream"] = true.into();
        body["stream_options"] = serde_json::json!({"include_usage": true});
        let req = self.request(Method::POST, "/v1/chat/completions").json(&body);
        let resp = check(self.send(req).await?).await?;
        Ok(data_stream(resp, parse_chat_chunk))
    }

    /// Non-streaming `POST /v1/chat/completions`; the raw response.
    pub async fn chat(&self, body: &Value) -> anyhow::Result<Value> {
        let req = self.request(Method::POST, "/v1/chat/completions").json(body);
        json(self.send(req).await?).await
    }

    /// Upload a WAV to `POST /v1/audio/transcriptions` with `stream=true`;
    /// yields segments as the server decodes them. A non-SSE answer is taken
    /// as the whole `verbose_json` result.
    pub async fn transcribe(&self, up: Upload<'_>) -> anyhow::Result<BoxStream<'static, anyhow::Result<Segment>>> {
        let file = tokio::fs::File::open(up.wav)
            .await
            .with_context(|| format!("opening {}", up.wav.display()))?;
        let len = file.metadata().await?.len();
        let sent = up.sent.clone();
        let chunks = futures::stream::try_unfold(file, move |mut f| {
            let sent = sent.clone();
            async move {
                let mut buf = vec![0u8; 256 * 1024];
                let n = f.read(&mut buf).await?;
                if n == 0 {
                    return Ok::<_, std::io::Error>(None);
                }
                buf.truncate(n);
                sent.fetch_add(n as u64, Ordering::Relaxed);
                Ok(Some((buf, f)))
            }
        });
        let part = Part::stream_with_length(Body::wrap_stream(chunks), len)
            .file_name(up.file_name)
            .mime_str("audio/wav")?;
        let mut form = Form::new()
            .part("file", part)
            .text("model", up.model)
            .text("response_format", "verbose_json")
            .text("stream", "true");
        if let Some(lang) = up.language {
            form = form.text("language", lang);
        }
        let req = self.request(Method::POST, "/v1/audio/transcriptions").multipart(form);
        let resp = check(self.send(req).await?).await?;
        if is_sse(&resp) {
            return Ok(data_stream(resp, parse_segment));
        }
        let segments = match resp.json::<TranscriptionResponse>().await? {
            TranscriptionResponse::Verbose(v) => v
                .segments
                .into_iter()
                .map(|s| Segment {
                    start: s.start,
                    end: s.end,
                    text: s.text,
                })
                .collect(),
            TranscriptionResponse::Json(j) => vec![Segment {
                start: 0.0,
                end: 0.0,
                text: j.text,
            }],
        };
        Ok(futures::stream::iter(segments.into_iter().map(Ok)).boxed())
    }

    pub async fn detect(&self, req: &VisionRequest) -> anyhow::Result<DetectResponse> {
        let req = self.request(Method::POST, "/halo/vision/detect").json(req);
        json(self.send(req).await?).await
    }

    pub async fn pose(&self, req: &VisionRequest) -> anyhow::Result<PoseResponse> {
        let req = self.request(Method::POST, "/halo/vision/pose").json(req);
        json(self.send(req).await?).await
    }

    /// Send `req` to the server in use. When the body can be replayed (not
    /// for streamed uploads), a 503 with Retry-After (halod restarting to
    /// free the chip) is retried after that delay, a few times, and a refused
    /// connection (halod between two processes) for a few seconds. With
    /// several servers, a refused connection first probes them again: when
    /// another one answers, the request and all later ones go there.
    async fn send(&self, req: RequestBuilder) -> anyhow::Result<Response> {
        let req = req
            .build()
            .map_err(|e| self.send_error(e, self.servers.current(), false))?;
        let path = self.servers.path_of(req.url()).map(str::to_owned);
        // `req` as sent to server `i`.
        let to = |mut req: Request, i: usize| {
            if let Some(path) = &path
                && let Ok(url) = Url::parse(&format!("{}{path}", self.servers.urls()[i]))
            {
                *req.url_mut() = url;
            }
            req
        };
        let t0 = std::time::Instant::now();
        let (mut retries_503, mut probed) = (0, false);
        while let Some(attempt) = req.try_clone() {
            let server = self.servers.current();
            let e = match self.http.execute(to(attempt, server)).await {
                Ok(resp) => match retry_after(&resp) {
                    Some(wait) if retries_503 < RETRIES_503 => {
                        retries_503 += 1;
                        tokio::time::sleep(wait).await;
                        continue;
                    }
                    _ => return Ok(resp),
                },
                Err(e) => e,
            };
            if e.is_connect() && !probed {
                probed = true;
                if self.servers.failover(&self.http, server).await {
                    continue;
                }
            }
            if e.is_connect() && t0.elapsed() < self.reconnect_for {
                tokio::time::sleep(Duration::from_millis(500)).await;
                continue;
            }
            return Err(self.send_error(e, server, probed));
        }
        // One attempt; a refused connection still moves the requests after
        // it to a server that answers.
        let server = self.servers.current();
        match self.http.execute(to(req, server)).await {
            Ok(resp) => Ok(resp),
            Err(e) => {
                let probed = e.is_connect();
                if probed {
                    self.servers.failover(&self.http, server).await;
                }
                Err(self.send_error(e, server, probed))
            }
        }
    }

    /// `server`: where the request went. `probed`: whether the others were
    /// probed after it refused the connection.
    fn send_error(&self, e: reqwest::Error, server: usize, probed: bool) -> anyhow::Error {
        let urls = self.servers.urls();
        let base = &urls[server];
        if e.is_connect() {
            let now = self.servers.current();
            if now != server {
                anyhow!("halod unreachable at {base}, switched to {}", urls[now])
            } else if probed && urls.len() > 1 {
                let others: Vec<_> = urls.iter().filter(|u| *u != base).map(String::as_str).collect();
                anyhow!("halod unreachable at {base} (also tried {})", others.join(", "))
            } else {
                anyhow!("halod unreachable at {base}")
            }
        } else if e.is_timeout() {
            anyhow!("halod at {base} did not answer in time")
        } else {
            anyhow!(e).context(format!("talking to {base}"))
        }
    }
}

const RETRIES_503: usize = 3;

/// The wait a 503 asks for, at most a minute.
fn retry_after(resp: &Response) -> Option<Duration> {
    if resp.status() != reqwest::StatusCode::SERVICE_UNAVAILABLE {
        return None;
    }
    let secs: u64 = resp
        .headers()
        .get(reqwest::header::RETRY_AFTER)?
        .to_str()
        .ok()?
        .parse()
        .ok()?;
    Some(Duration::from_secs(secs.min(60)))
}

fn is_sse(resp: &Response) -> bool {
    resp.headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.starts_with("text/event-stream"))
}

/// Turn an error status into `http <code> · <server message>`.
pub async fn check(resp: Response) -> anyhow::Result<Response> {
    let status = resp.status();
    if status.is_success() {
        return Ok(resp);
    }
    let body = resp.text().await.unwrap_or_default();
    let mut msg = error_message(&body);
    if status == reqwest::StatusCode::UNAUTHORIZED {
        msg = format!("token refused ({msg}); set HALO_TOKEN or \"token\" in the config file");
    }
    bail!("http {} · {msg}", status.as_u16())
}

/// The message of an OpenAI, Anthropic or halo error body, else the text.
pub fn error_message(body: &str) -> String {
    let text = || crate::text::truncate(body.trim(), 200);
    let Ok(v) = serde_json::from_str::<Value>(body) else {
        return text();
    };
    let found = v
        .get("error")
        .map(error_value)
        .or_else(|| v.get("message").and_then(Value::as_str).map(str::to_owned));
    found.unwrap_or_else(text)
}

/// `{"message": …}` or a bare string, as found under `"error"`.
fn error_value(e: &Value) -> String {
    e.get("message")
        .and_then(Value::as_str)
        .or_else(|| e.as_str())
        .map_or_else(|| e.to_string(), str::to_owned)
}

/// Decode a JSON body, turning error statuses into their server message.
pub async fn json<T: DeserializeOwned>(resp: Response) -> anyhow::Result<T> {
    let bytes = check(resp).await?.bytes().await?;
    serde_json::from_slice(&bytes).context("halod sent invalid JSON")
}

/// The `data:` payloads of an SSE body, parsed by `parse` (`Ok(None)` skips
/// one), up to `[DONE]`. A body that ends without `[DONE]` is an error, so
/// a dropped connection never looks like a finished answer.
fn data_stream<T: Send + 'static>(
    resp: Response,
    parse: fn(&str) -> anyhow::Result<Option<T>>,
) -> BoxStream<'static, anyhow::Result<T>> {
    let msgs = sse::messages(resp);
    futures::stream::unfold(Some(msgs), move |state| async move {
        let mut msgs = state?;
        loop {
            let item = match msgs.next().await {
                None => Err(anyhow!("the stream ended before [DONE]")),
                Some(Err(e)) => Err(anyhow!(e).context("the stream broke")),
                Some(Ok(m)) if m.data == "[DONE]" => return None,
                Some(Ok(m)) => match parse(&m.data) {
                    Ok(None) => continue,
                    Ok(Some(v)) => return Some((Ok(v), Some(msgs))),
                    Err(e) => Err(e),
                },
            };
            return Some((item, None));
        }
    })
    .boxed()
}

/// One transcription event: a segment, or `{"error": …}`.
pub fn parse_segment(data: &str) -> anyhow::Result<Option<Segment>> {
    let v: Value = serde_json::from_str(data).context("bad segment JSON")?;
    if let Some(e) = v.get("error") {
        bail!("{}", error_value(e));
    }
    if v.get("text").is_none() {
        return Ok(None);
    }
    Ok(Some(serde_json::from_value(v).context("bad segment JSON")?))
}

/// One `chat.completion.chunk`, or `{"error": …}`.
pub fn parse_chat_chunk(data: &str) -> anyhow::Result<Option<ChatChunk>> {
    let v: Value = serde_json::from_str(data).context("bad chat chunk JSON")?;
    if let Some(e) = v.get("error") {
        bail!("{}", error_value(e));
    }
    let choice = &v["choices"][0];
    let tokens = |k: &str| v["usage"][k].as_u64().map(|n| n as u32);
    Ok(Some(ChatChunk {
        text: choice["delta"]["content"].as_str().unwrap_or_default().to_owned(),
        finish: choice["finish_reason"].as_str().map(str::to_owned),
        usage: tokens("prompt_tokens")
            .zip(tokens("completion_tokens"))
            .map(|(prompt_tokens, completion_tokens)| Usage {
                prompt_tokens,
                completion_tokens,
            }),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_and_errors() {
        let seg = parse_segment(r#"{"id":0,"start":1.5,"end":3.0,"text":" Bonjour"}"#)
            .unwrap()
            .unwrap();
        assert_eq!((seg.start, seg.end, seg.text.as_str()), (1.5, 3.0, " Bonjour"));
        let err = parse_segment(r#"{"error":{"message":"device busy"}}"#).unwrap_err();
        assert_eq!(err.to_string(), "device busy");
        assert_eq!(parse_segment(r#"{"error":"boom"}"#).unwrap_err().to_string(), "boom");
        assert_eq!(parse_segment(r#"{"progress":0.5}"#).unwrap(), None);
    }

    #[test]
    fn chat_chunks() {
        let c = parse_chat_chunk(
            r#"{"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"three "},"finish_reason":null}]}"#,
        )
        .unwrap()
        .unwrap();
        assert_eq!((c.text.as_str(), c.finish, c.usage), ("three ", None, None));
        let last = parse_chat_chunk(
            r#"{"choices":[{"delta":{},"finish_reason":"length"}],"usage":{"prompt_tokens":5,"completion_tokens":7}}"#,
        )
        .unwrap()
        .unwrap();
        assert_eq!(last.finish.as_deref(), Some("length"));
        assert_eq!(
            last.usage,
            Some(Usage {
                prompt_tokens: 5,
                completion_tokens: 7
            })
        );
        let usage_only = parse_chat_chunk(r#"{"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":2}}"#)
            .unwrap()
            .unwrap();
        assert_eq!(usage_only.text, "");
        assert!(parse_chat_chunk(r#"{"error":{"message":"too long"}}"#).is_err());
    }

    #[test]
    fn error_messages() {
        assert_eq!(
            error_message(r#"{"error":{"message":"no such model","type":"not_found_error"}}"#),
            "no such model"
        );
        assert_eq!(
            error_message(r#"{"type":"error","error":{"type":"x","message":"anthropic"}}"#),
            "anthropic"
        );
        assert_eq!(
            error_message(r#"{"ok":false,"message":"no active request r"}"#),
            "no active request r"
        );
        assert_eq!(error_message("  plain text\n"), "plain text");
    }

    #[test]
    fn host_strips_the_scheme() {
        let c = Client::new("http://hailo-host:8840/", None).unwrap();
        assert_eq!((c.base(), c.host()), ("http://hailo-host:8840", "hailo-host:8840"));
    }
}
