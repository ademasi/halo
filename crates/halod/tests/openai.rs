//! OpenAI-compatible routes on the fake backend.

mod common;

use axum::http::StatusCode;
use common::*;
use serde_json::{Value, json};

fn user(text: &str) -> Value {
    json!([{"role": "user", "content": text}])
}

fn weather_tool() -> Value {
    json!([{"type": "function", "function": {"name": "get_weather", "description": "Weather now", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}])
}

/// Concatenated `delta.content` of a chunk stream, and its chunks.
fn streamed(r: &Reply) -> (String, Vec<Value>) {
    let events = r.sse();
    assert_eq!(events.last().unwrap().1, "[DONE]");
    let chunks = r.sse_json();
    let text = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    (text, chunks)
}

#[tokio::test]
async fn models_list_and_lookup() {
    let app = app();
    let r = get(&app, "/v1/models").await;
    assert_eq!(r.status, StatusCode::OK);
    let v = r.json();
    assert_eq!(v["object"], "list");
    let data = v["data"].as_array().unwrap();
    let qwen = data.iter().find(|m| m["id"] == "qwen3-vl-2b").unwrap();
    assert_eq!(
        (
            &qwen["object"],
            &qwen["owned_by"],
            &qwen["kind"],
            &qwen["context_length"]
        ),
        (&json!("model"), &json!("halo"), &json!("vlm"), &json!(2048))
    );
    assert_eq!(qwen["state"], "unloaded");
    let whisper = data.iter().find(|m| m["id"] == "whisper-small").unwrap();
    assert!(whisper["context_length"].is_null());

    assert_eq!(get(&app, "/v1/models/whisper-1").await.json()["id"], "whisper-small");
    let missing = get(&app, "/v1/models/nope").await;
    assert_eq!(missing.status, StatusCode::NOT_FOUND);
    assert_eq!(missing.json()["error"]["type"], "not_found_error");
}

#[tokio::test]
async fn ps_lists_the_default_chat_model_first() {
    let app = app();
    let models = get(&app, "/api/ps").await.json()["models"].clone();
    assert_eq!(models.as_array().unwrap().len(), 1);
    assert_eq!(
        (&models[0]["model"], &models[0]["name"]),
        (&json!("qwen3-vl-2b"), &json!("qwen3-vl-2b"))
    );
    assert_eq!(models[0]["context_length"], 2048);
    assert!(models[0]["expires_at"].as_str().unwrap().ends_with('Z'));

    // Loading it (here with an image) changes nothing: it is listed once.
    let image = format!("data:image/png;base64,{}", png_base64(8, 8));
    let body = json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": image}}]}]});
    assert_eq!(
        post_json(&app, "/v1/chat/completions", &body).await.status,
        StatusCode::OK
    );
    let names: Vec<Value> = get(&app, "/api/ps").await.json()["models"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["name"].clone())
        .collect();
    assert_eq!(names, [json!("qwen3-vl-2b")]);
}

#[tokio::test]
async fn chat_completion() {
    let app = app();
    let r = post_json(
        &app,
        "/v1/chat/completions",
        &json!({"model": "gpt-4o", "messages": user("one two three")}),
    )
    .await;
    assert_eq!(r.status, StatusCode::OK);
    assert!(r.header("x-request-id").starts_with("req_"));
    let v = r.json();
    assert_eq!(v["object"], "chat.completion");
    assert!(v["id"].as_str().unwrap().starts_with("chatcmpl-"));
    assert_eq!(v["model"], "qwen3-vl-2b");
    let choice = &v["choices"][0];
    assert_eq!(
        choice["message"],
        json!({"role": "assistant", "content": "three two one", "refusal": null})
    );
    assert_eq!(choice["finish_reason"], "stop");
    assert_eq!(
        v["usage"],
        json!({"prompt_tokens": 6, "completion_tokens": 3, "total_tokens": 9})
    );
}

#[tokio::test]
async fn chat_stream_with_and_without_usage() {
    let app = app();
    let body = json!({"messages": user("a b c"), "stream": true});
    let r = post_json(&app, "/v1/chat/completions", &body).await;
    let (text, chunks) = streamed(&r);
    assert_eq!(text, "c b a");
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    assert!(
        chunks
            .iter()
            .all(|c| c["object"] == "chat.completion.chunk" && c.get("usage").is_none())
    );
    assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "stop");

    let body =
        json!({"messages": user("a b c"), "stream": true, "stream_options": {"include_usage": true}, "max_tokens": 2});
    let r = post_json(&app, "/v1/chat/completions", &body).await;
    let (text, chunks) = streamed(&r);
    assert_eq!(text, "c b ");
    let last = chunks.last().unwrap();
    assert_eq!(last["choices"], json!([]));
    assert_eq!(last["usage"]["completion_tokens"], 2);
    assert_eq!(chunks[chunks.len() - 2]["choices"][0]["finish_reason"], "length");
    assert!(chunks[..chunks.len() - 1].iter().all(|c| c["usage"].is_null()));
}

#[tokio::test]
async fn tool_calls() {
    let app = app();
    let body = json!({"messages": user("weather in Bern?"), "tools": weather_tool()});
    let v = post_json(&app, "/v1/chat/completions", &body).await.json();
    let choice = &v["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert!(choice["message"]["content"].is_null());
    let call = &choice["message"]["tool_calls"][0];
    assert!(call["id"].as_str().unwrap().starts_with("call_"));
    assert_eq!(call["type"], "function");
    assert_eq!(call["function"], json!({"name": "get_weather", "arguments": "{}"}));

    let mut stream = body.clone();
    stream["stream"] = json!(true);
    let r = post_json(&app, "/v1/chat/completions", &stream).await;
    let (text, chunks) = streamed(&r);
    assert_eq!(text, "", "the call is not shown as text");
    let calls = chunks
        .iter()
        .find_map(|c| c["choices"][0]["delta"]["tool_calls"].as_array())
        .unwrap();
    assert_eq!(
        (calls[0]["index"].clone(), calls[0]["function"]["name"].clone()),
        (json!(0), json!("get_weather"))
    );
    assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "tool_calls");

    // The round trip: the tool result goes back and the model answers in text.
    let messages = json!([
        {"role": "user", "content": "weather in Bern?"},
        {"role": "assistant", "content": null, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": "sunny and warm"},
    ]);
    let v = post_json(
        &app,
        "/v1/chat/completions",
        &json!({"messages": messages, "tools": weather_tool()}),
    )
    .await
    .json();
    assert_eq!(v["choices"][0]["message"]["content"], "warm and sunny");

    let none = json!({"messages": user("x y"), "tools": weather_tool(), "tool_choice": "none"});
    let v = post_json(&app, "/v1/chat/completions", &none).await.json();
    assert_eq!(v["choices"][0]["message"]["content"], "y x");
}

#[tokio::test]
async fn stop_sequences() {
    let app = app();
    let body = json!({"messages": user("one two three four"), "stop": ["two"]});
    let v = post_json(&app, "/v1/chat/completions", &body).await.json();
    assert_eq!(v["choices"][0]["message"]["content"], "four three ");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    let body = json!({"messages": user("one two"), "stop": "zzz", "stream": true});
    let (text, _) = streamed(&post_json(&app, "/v1/chat/completions", &body).await);
    assert_eq!(text, "two one");
}

#[tokio::test]
async fn images_go_to_the_vlm() {
    let app = app();
    let image = format!("data:image/png;base64,{}", png_base64(64, 48));
    let messages = json!([{"role": "user", "content": [{"type": "text", "text": "what is this?"}, {"type": "image_url", "image_url": {"url": image}}]}]);
    let v = post_json(
        &app,
        "/v1/chat/completions",
        &json!({"model": "gpt-4o", "messages": messages}),
    )
    .await
    .json();
    assert_eq!(v["model"], "qwen3-vl-2b");
    assert_eq!(v["choices"][0]["message"]["content"], "fake image 512x288");

    let remote = json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}]}]);
    let r = post_json(&app, "/v1/chat/completions", &json!({"messages": remote})).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST);
    assert!(r.json()["error"]["message"].as_str().unwrap().contains("data: URI"));

    let broken = json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]);
    let r = post_json(&app, "/v1/chat/completions", &json!({"messages": broken})).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST, "{}", r.text());
}

#[tokio::test]
async fn errors_use_the_openai_envelope() {
    let app = app();
    let long = "w ".repeat(3000);
    let r = post_json(
        &app,
        "/v1/chat/completions",
        &json!({"messages": user(&long), "stream": true}),
    )
    .await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST);
    let msg = r.json()["error"]["message"].as_str().unwrap().to_owned();
    assert!(
        msg.contains("3003") && msg.contains("2048") && msg.contains("context length"),
        "{msg}"
    );
    assert_eq!(r.json()["error"]["type"], "invalid_request_error");

    let req = axum::http::Request::post("/v1/chat/completions")
        .header("authorization", "Bearer secret")
        .body(axum::body::Body::from("{not json"))
        .unwrap();
    let r = send(&app, req).await;
    assert_eq!(r.status, StatusCode::BAD_REQUEST);
    assert!(
        r.json()["error"]["message"]
            .as_str()
            .unwrap()
            .contains("invalid request body")
    );

    for body in [
        json!({"messages": []}),
        json!({"messages": user("x"), "n": 2}),
        json!({"messages": [{"role": "robot", "content": "x"}]}),
        json!({"messages": user("x"), "model": "whisper-small"}),
    ] {
        let r = post_json(&app, "/v1/chat/completions", &body).await;
        assert_eq!(r.status, StatusCode::BAD_REQUEST, "{body}: {}", r.text());
        assert!(r.json()["error"]["message"].is_string());
    }
}

#[tokio::test]
async fn reasoning_content_only_with_reasoning_effort() {
    let app = app();
    // The fake reverses the prompt: its reply opens with `<think> hmm </think>`.
    let mut body = json!({"messages": user("Hello </think> hmm <think>")});
    let v = post_json(&app, "/v1/chat/completions", &body).await.json();
    let message = &v["choices"][0]["message"];
    assert_eq!(message["content"], "Hello");
    assert!(message.get("reasoning_content").is_none());

    body["reasoning_effort"] = json!("low");
    let v = post_json(&app, "/v1/chat/completions", &body).await.json();
    let message = &v["choices"][0]["message"];
    assert_eq!(
        (&message["content"], &message["reasoning_content"]),
        (&json!("Hello"), &json!(" hmm "))
    );

    body["stream"] = json!(true);
    let (text, chunks) = streamed(&post_json(&app, "/v1/chat/completions", &body).await);
    let reasoning: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["reasoning_content"].as_str())
        .collect();
    assert_eq!((text.as_str(), reasoning.as_str()), ("Hello", " hmm "));
}

#[tokio::test]
async fn tools_and_images_together_reach_the_vlm() {
    let app = app();
    let image = format!("data:image/png;base64,{}", png_base64(16, 16));
    let messages = json!([{"role": "user", "content": [{"type": "text", "text": "where?"}, {"type": "image_url", "image_url": {"url": image}}]}]);
    let r = post_json(
        &app,
        "/v1/chat/completions",
        &json!({"messages": messages, "tools": weather_tool()}),
    )
    .await;
    assert_eq!(r.status, StatusCode::OK);
    let v = r.json();
    assert_eq!(v["model"], "qwen3-vl-2b");
}
