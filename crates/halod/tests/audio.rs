//! Transcription routes on the fake backend, shaped after what flm-transcribe
//! sends and parses.

mod common;

use axum::http::StatusCode;
use common::*;
use serde_json::json;

const PATH: &str = "/v1/audio/transcriptions";

/// flm-transcribe's fields: original file name, `model=whisper-v3`,
/// `response_format=verbose_json`, plus `stream=true` on the streaming path.
async fn flm(app: &axum::Router, name: &str, file: &[u8], stream: bool) -> Reply {
    let mut fields: Vec<(&str, Option<&str>, &[u8])> = vec![
        ("file", Some(name), file),
        ("model", None, b"whisper-v3"),
        ("response_format", None, b"verbose_json"),
    ];
    if stream {
        fields.push(("stream", None, b"true"));
    }
    post_form(app, PATH, &fields).await
}

#[tokio::test]
async fn flm_probe_gets_an_empty_json_object() {
    let app = app();
    let r = flm(&app, "probe.wav", &wav(16_000, 1.0, false), false).await;
    assert_eq!(r.status, StatusCode::OK);
    let v = r.json();
    assert_eq!((&v["text"], &v["segments"]), (&json!(""), &json!([])));
    assert_eq!(v["duration"], 1.0);
}

#[tokio::test]
async fn streamed_segments_then_done() {
    let app = app();
    let r = flm(&app, "meeting.wav", &wav(16_000, 25.0, true), true).await;
    assert_eq!(r.status, StatusCode::OK);
    assert!(r.header("x-request-id").starts_with("req_"));
    let events = r.sse();
    assert_eq!(events.last().unwrap().1, "[DONE]");
    let segs = r.sse_json();
    assert_eq!(segs.len(), 3);
    assert_eq!(
        (&segs[2]["id"], &segs[2]["start"], &segs[2]["end"], &segs[2]["text"]),
        (&json!(2), &json!(20.0), &json!(25.0), &json!("fake segment 2"))
    );
    assert!(
        segs.iter()
            .all(|s| s.get("error").is_none() && s["type"] == "transcript.text.delta")
    );
}

#[tokio::test]
async fn verbose_json_and_other_formats() {
    let app = app();
    let audio = wav(44_100, 12.0, true);
    let v = flm(&app, "a.wav", &audio, false).await.json();
    assert_eq!(v["task"], "transcribe");
    assert_eq!(v["language"], "auto");
    assert_eq!(v["duration"], 12.0);
    assert_eq!(v["text"], "fake segment 0 fake segment 1");
    assert_eq!(v["segments"][1]["start"], 10.0);

    let form = |fmt: &'static str| {
        vec![
            ("file", Some("a.wav"), audio.as_slice()),
            ("response_format", None, fmt.as_bytes()),
            ("language", None, b"fr".as_slice()),
        ]
    };
    let r = post_form(&app, PATH, &form("json")).await;
    assert_eq!(r.json(), json!({"text": "fake segment 0 fake segment 1"}));
    let r = post_form(&app, PATH, &form("text")).await;
    assert_eq!(
        (r.header("content-type"), r.text().as_str()),
        ("text/plain; charset=utf-8", "fake segment 0 fake segment 1\n")
    );
    let srt = post_form(&app, PATH, &form("srt")).await.text();
    assert!(
        srt.starts_with("1\n00:00:00,000 --> 00:00:10,000\nfake segment 0\n\n2\n"),
        "{srt}"
    );
    let vtt = post_form(&app, PATH, &form("vtt")).await.text();
    assert!(vtt.starts_with("WEBVTT\n\n00:00:00.000 --> 00:00:10.000\n"), "{vtt}");
    assert_eq!(
        post_form(&app, PATH, &form("verbose_json")).await.json()["language"],
        "fr"
    );
    assert_eq!(
        post_form(&app, PATH, &form("xml")).await.status,
        StatusCode::BAD_REQUEST
    );

    let v = post_form(
        &app,
        "/v1/audio/translations",
        &[
            ("file", Some("a.wav"), &audio),
            ("response_format", None, b"verbose_json"),
        ],
    )
    .await
    .json();
    assert_eq!(v["task"], "translate");
}

#[tokio::test]
async fn flac_works_and_opus_is_refused_with_415() {
    let app = app();
    let flac = include_bytes!("fixtures/tone16k.flac");
    let r = flm(&app, "call.flac", flac, false).await;
    assert_eq!(r.status, StatusCode::OK);
    assert_eq!(r.json()["segments"][0]["text"], "fake segment 0");

    let r = flm(&app, "meeting.ogg", include_bytes!("fixtures/tone48k.opus.ogg"), true).await;
    assert_eq!(r.status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    let msg = r.json()["error"]["message"].as_str().unwrap().to_owned();
    assert!(
        msg.contains("opus") && msg.contains("send wav (the halo client converts with ffmpeg)"),
        "{msg}"
    );
}

#[tokio::test]
async fn bad_requests() {
    let app = app();
    let r = post_form(&app, PATH, &[("model", None, b"whisper-1")]).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST);
    assert!(r.json()["error"]["message"].as_str().unwrap().contains("file"));

    let audio = wav(16_000, 1.0, true);
    let r = post_form(
        &app,
        PATH,
        &[("file", Some("a.wav"), &audio), ("model", None, b"qwen3-vl-2b")],
    )
    .await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST);
    let r = post_form(&app, PATH, &[("file", Some("a.wav"), &wav(16_000, 0.0, false))]).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST);
    let r = post_form(
        &app,
        PATH,
        &[("file", Some("a.wav"), &audio), ("model", None, b"whisper-base")],
    )
    .await;
    assert_eq!(r.status, StatusCode::OK, "a named asr model is used");

    let r = post_json(&app, PATH, &json!({"file": "x"})).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "not multipart: {}", r.text());
    assert!(r.json()["error"].is_object());
}
