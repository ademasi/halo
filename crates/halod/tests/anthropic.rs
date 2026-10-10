//! Anthropic Messages routes on the fake backend.

mod common;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use common::*;
use serde_json::{Value, json};

async fn post(app: &axum::Router, path: &str, body: &Value) -> Reply {
    let req = Request::post(path)
        .header("x-api-key", TOKEN)
        .header("anthropic-version", "2023-06-01")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    send(app, req).await
}

fn request(text: &str) -> Value {
    json!({"model": "claude-sonnet-4-5", "max_tokens": 100, "messages": [{"role": "user", "content": text}]})
}

fn with_tools(mut body: Value) -> Value {
    body["tools"] = json!([{"name": "get_weather", "description": "Weather now", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}]);
    body
}

#[tokio::test]
async fn message() {
    let app = app();
    let mut body = request("one two three");
    body["system"] = json!("be brief");
    let r = post(&app, "/v1/messages", &body).await;
    assert_eq!(r.status, StatusCode::OK);
    assert!(r.header("request-id").starts_with("req_"));
    let v = r.json();
    assert!(v["id"].as_str().unwrap().starts_with("msg_"));
    assert_eq!(
        (&v["type"], &v["role"], &v["model"]),
        (&json!("message"), &json!("assistant"), &json!("qwen3-vl-2b"))
    );
    assert_eq!(v["content"], json!([{"type": "text", "text": "three two one"}]));
    assert_eq!(
        (&v["stop_reason"], &v["stop_sequence"]),
        (&json!("end_turn"), &Value::Null)
    );
    // 6 tokens for the user turn, 5 for the system prompt.
    assert_eq!(
        (&v["usage"]["input_tokens"], &v["usage"]["output_tokens"]),
        (&json!(11), &json!(3))
    );
}

#[tokio::test]
async fn stream_event_sequence() {
    let app = app();
    let mut body = request("a b c");
    body["stream"] = json!(true);
    let r = post(&app, "/v1/messages", &body).await;
    let events = r.sse();
    let names: Vec<&str> = events.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        [
            "message_start",
            "ping",
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop"
        ]
    );
    let data = r.sse_json();
    for ((name, _), d) in events.iter().zip(&data) {
        assert_eq!(d["type"], name.as_str(), "event name matches the data type");
    }
    assert_eq!(data[0]["message"]["content"], json!([]));
    assert!(data[0]["message"]["stop_reason"].is_null());
    let text: String = data.iter().filter_map(|d| d["delta"]["text"].as_str()).collect();
    assert_eq!(text, "c b a");
    assert_eq!(
        data[7]["delta"],
        json!({"stop_reason": "end_turn", "stop_sequence": null})
    );
    assert_eq!(data[7]["usage"]["output_tokens"], 3);
    assert_eq!(data[7]["usage"]["input_tokens"], 6);
}

#[tokio::test]
async fn tool_use_round_trip() {
    let app = app();
    let v = post(&app, "/v1/messages", &with_tools(request("weather?")))
        .await
        .json();
    assert_eq!(v["stop_reason"], "tool_use");
    let call = v["content"][0].clone();
    assert_eq!(
        (&call["type"], &call["name"], &call["input"]),
        (&json!("tool_use"), &json!("get_weather"), &json!({}))
    );
    assert!(call["id"].as_str().unwrap().starts_with("toolu_"));

    let mut body = with_tools(request("weather?"));
    body["stream"] = json!(true);
    let data = post(&app, "/v1/messages", &body).await.sse_json();
    let start = data.iter().find(|d| d["type"] == "content_block_start").unwrap();
    assert_eq!(
        (&start["index"], &start["content_block"]["type"]),
        (&json!(0), &json!("tool_use"))
    );
    assert_eq!(start["content_block"]["input"], json!({}));
    let delta = data.iter().find(|d| d["type"] == "content_block_delta").unwrap();
    assert_eq!(
        delta["delta"],
        json!({"type": "input_json_delta", "partial_json": "{}"})
    );
    let stop = data.iter().find(|d| d["type"] == "message_delta").unwrap();
    assert_eq!(stop["delta"]["stop_reason"], "tool_use");

    let mut body = with_tools(request("weather?"));
    body["messages"] = json!([
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": [call]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call["id"], "content": "sunny"}, {"type": "text", "text": "and tomorrow then"}]},
    ]);
    // The last message is from the user again, so the fake calls the tool again.
    assert_eq!(
        post(&app, "/v1/messages", &body).await.json()["stop_reason"],
        "tool_use"
    );
    body["tool_choice"] = json!({"type": "none"});
    let v = post(&app, "/v1/messages", &body).await.json();
    assert_eq!(v["content"][0]["text"], "then tomorrow and");
}

#[tokio::test]
async fn images_stops_and_limits() {
    let app = app();
    let body = json!({"model": "claude-x", "max_tokens": 50, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_base64(10, 10)}},
        {"type": "text", "text": "what is it?"},
    ]}]});
    let v = post(&app, "/v1/messages", &body).await.json();
    assert_eq!(
        (&v["model"], &v["content"][0]["text"]),
        (&json!("qwen3-vl-2b"), &json!("fake image 512x288"))
    );

    let mut body = request("one two three four");
    body["stop_sequences"] = json!(["two"]);
    let v = post(&app, "/v1/messages", &body).await.json();
    assert_eq!(v["content"][0]["text"], "four three ");
    assert_eq!(
        (&v["stop_reason"], &v["stop_sequence"]),
        (&json!("stop_sequence"), &json!("two"))
    );

    let mut body = request("one two three four");
    body["max_tokens"] = json!(1);
    let v = post(&app, "/v1/messages", &body).await.json();
    assert_eq!(
        (&v["stop_reason"], &v["content"][0]["text"]),
        (&json!("max_tokens"), &json!("four "))
    );
}

#[tokio::test]
async fn count_tokens() {
    let app = app();
    let body = json!({"model": "claude-x", "system": "s", "messages": [{"role": "user", "content": "a b c"}]});
    let r = post(&app, "/v1/messages/count_tokens", &body).await;
    assert_eq!((r.status, r.json()), (StatusCode::OK, json!({"input_tokens": 10})));
}

#[tokio::test]
async fn errors_use_the_anthropic_envelope() {
    let app = app();
    let cases = [
        (
            json!({"model": "x", "messages": [{"role": "user", "content": "hi"}]}),
            "max_tokens",
        ),
        (request(&"w ".repeat(3000)), "context length"),
        (
            json!({"model": "x", "max_tokens": 5, "messages": []}),
            "at least one message",
        ),
        (
            with_tools(
                json!({"model": "x", "max_tokens": 5, "messages": [{"role": "user", "content": [{"type": "document", "source": {}}]}]}),
            ),
            "document",
        ),
    ];
    for (body, needle) in cases {
        let r = post(&app, "/v1/messages", &body).await;
        assert_eq!(r.status, StatusCode::BAD_REQUEST, "{body}");
        let v = r.json();
        assert_eq!(
            (&v["type"], &v["error"]["type"]),
            (&json!("error"), &json!("invalid_request_error"))
        );
        assert!(v["error"]["message"].as_str().unwrap().contains(needle), "{v}");
    }
    let mut streamed = request(&"w ".repeat(3000));
    streamed["stream"] = json!(true);
    let r = post(&app, "/v1/messages", &streamed).await;
    assert_eq!(
        r.status,
        StatusCode::BAD_REQUEST,
        "overflow is reported before the stream starts"
    );
    let r = post(
        &app,
        "/v1/messages",
        &json!({"model": "whisper-small", "max_tokens": 5, "messages": [{"role": "user", "content": "x"}]}),
    )
    .await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST);
}

/// The fake reverses the prompt word by word, so this prompt makes it open
/// its reply with `<think> hmm </think>`.
const THINKS: &str = "Hello </think> hmm <think>";

#[tokio::test]
async fn thinking_is_dropped_unless_asked_for() {
    let app = app();
    let v = post(&app, "/v1/messages", &request(THINKS)).await.json();
    assert_eq!(v["content"], json!([{"type": "text", "text": "Hello"}]));

    let mut body = request(THINKS);
    body["thinking"] = json!({"type": "enabled", "budget_tokens": 1024});
    let v = post(&app, "/v1/messages", &body).await.json();
    assert_eq!(
        v["content"],
        json!([{"type": "thinking", "thinking": " hmm ", "signature": ""}, {"type": "text", "text": "Hello"}])
    );

    body["stream"] = json!(true);
    let data = post(&app, "/v1/messages", &body).await.sse_json();
    let blocks: Vec<(String, Value)> = data
        .iter()
        .filter(|d| d["type"] != "content_block_delta")
        .map(|d| (d["type"].as_str().unwrap().to_owned(), d["index"].clone()))
        .collect();
    let at = |name: &str, i: u64| (name.to_owned(), json!(i));
    assert_eq!(
        blocks[2..6],
        [
            at("content_block_start", 0),
            at("content_block_stop", 0),
            at("content_block_start", 1),
            at("content_block_stop", 1)
        ]
    );
    assert_eq!(data[2]["content_block"]["type"], "thinking");
    let thinking: String = data.iter().filter_map(|d| d["delta"]["thinking"].as_str()).collect();
    let text: String = data.iter().filter_map(|d| d["delta"]["text"].as_str()).collect();
    assert_eq!((thinking.as_str(), text.as_str()), (" hmm ", "Hello"));

    // A model that does not think just answers.
    let v = post(&app, "/v1/messages", &{
        let mut b = request("a b");
        b["thinking"] = json!({"type": "enabled", "budget_tokens": 1024});
        b
    })
    .await
    .json();
    assert_eq!(v["content"], json!([{"type": "text", "text": "b a"}]));
}

#[tokio::test]
async fn count_tokens_counts_the_tools() {
    let app = app();
    let plain = post(&app, "/v1/messages/count_tokens", &request("a b")).await.json()["input_tokens"]
        .as_u64()
        .unwrap();
    let tools = post(&app, "/v1/messages/count_tokens", &with_tools(request("a b")))
        .await
        .json()["input_tokens"]
        .as_u64()
        .unwrap();
    assert!(tools > plain, "{tools} vs {plain}");
}

#[tokio::test]
async fn a_default_system_prompt_is_added_only_when_there_is_none() {
    let count = |app: axum::Router, body: Value| async move {
        post(&app, "/v1/messages/count_tokens", &body).await.json()["input_tokens"]
            .as_u64()
            .unwrap()
    };
    let bare = count(app(), request("a b")).await;
    let defaulted = count(default_app(), request("a b")).await;
    assert!(defaulted > bare, "{defaulted} vs {bare}");
    let mut own = request("a b");
    own["system"] = json!("Short.");
    assert_eq!(count(default_app(), own.clone()).await, count(app(), own).await);
}
