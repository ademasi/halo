//! Helpers for the HTTP tests: requests against the fake app and SSE parsing.

#![allow(dead_code)]

use axum::Router;
use axum::body::Body;
use axum::http::{HeaderMap, Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

pub const TOKEN: &str = "secret";

/// No default system prompt, so token counts are those of the request.
pub fn app() -> Router {
    halod::fake_app(halod::Config {
        token: TOKEN.into(),
        default_system_prompt: String::new(),
        ..halod::Config::default()
    })
    .0
}

/// The app with its default config (default system prompt included).
pub fn default_app() -> Router {
    halod::fake_app(halod::Config {
        token: TOKEN.into(),
        ..halod::Config::default()
    })
    .0
}

pub struct Reply {
    pub status: StatusCode,
    pub headers: HeaderMap,
    pub body: Vec<u8>,
}

impl Reply {
    pub fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&self.body)))
    }

    pub fn text(&self) -> String {
        String::from_utf8(self.body.clone()).unwrap()
    }

    pub fn header(&self, name: &str) -> &str {
        self.headers.get(name).and_then(|v| v.to_str().ok()).unwrap_or("")
    }

    /// `(event name, data)` of every SSE message; comments are skipped.
    pub fn sse(&self) -> Vec<(String, String)> {
        assert!(
            self.header("content-type").starts_with("text/event-stream"),
            "{}",
            self.text()
        );
        self.text()
            .split("\n\n")
            .filter_map(|block| {
                let mut name = String::new();
                let mut data = Vec::new();
                for line in block.lines() {
                    if let Some(v) = line.strip_prefix("event:") {
                        name = v.trim().into();
                    } else if let Some(v) = line.strip_prefix("data:") {
                        data.push(v.trim_start());
                    }
                }
                (!data.is_empty()).then(|| (name, data.join("\n")))
            })
            .collect()
    }

    /// The SSE data payloads that are JSON.
    pub fn sse_json(&self) -> Vec<Value> {
        self.sse()
            .iter()
            .filter_map(|(_, d)| serde_json::from_str(d).ok())
            .collect()
    }
}

pub async fn send(app: &Router, req: Request<Body>) -> Reply {
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = resp.into_body().collect().await.unwrap().to_bytes().to_vec();
    Reply { status, headers, body }
}

pub async fn post_json(app: &Router, path: &str, body: &Value) -> Reply {
    let req = Request::post(path)
        .header("authorization", format!("Bearer {TOKEN}"))
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    send(app, req).await
}

pub async fn get(app: &Router, path: &str) -> Reply {
    let req = Request::get(path)
        .header("x-api-key", TOKEN)
        .body(Body::empty())
        .unwrap();
    send(app, req).await
}

/// A multipart form: `(name, Some(filename), bytes)` for files, `None` for text.
pub async fn post_form(app: &Router, path: &str, fields: &[(&str, Option<&str>, &[u8])]) -> Reply {
    const BOUNDARY: &str = "halo-test-boundary";
    let mut body = Vec::new();
    for (name, filename, value) in fields {
        body.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
        match filename {
            Some(f) => body.extend_from_slice(
                format!(
                    "Content-Disposition: form-data; name=\"{name}\"; filename=\"{f}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
                )
                .as_bytes(),
            ),
            None => body.extend_from_slice(format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes()),
        }
        body.extend_from_slice(value);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
    let req = Request::post(path)
        .header("authorization", format!("Bearer {TOKEN}"))
        .header("content-type", format!("multipart/form-data; boundary={BOUNDARY}"))
        .body(Body::from(body))
        .unwrap();
    send(app, req).await
}

/// 16-bit mono WAV: `seconds` of a tone (or silence) at `rate`.
pub fn wav(rate: u32, seconds: f32, tone: bool) -> Vec<u8> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut buf = std::io::Cursor::new(Vec::new());
    let mut w = hound::WavWriter::new(&mut buf, spec).unwrap();
    for i in 0..(rate as f32 * seconds) as usize {
        let v = if tone { (i as f32 * 0.05).sin() * 8000.0 } else { 0.0 };
        w.write_sample(v as i16).unwrap();
    }
    w.finalize().unwrap();
    buf.into_inner()
}

/// A tiny PNG as a base64 string.
pub fn png_base64(w: u32, h: u32) -> String {
    use base64::Engine;
    let mut png = Vec::new();
    image::RgbImage::new(w, h)
        .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .unwrap();
    base64::engine::general_purpose::STANDARD.encode(png)
}
